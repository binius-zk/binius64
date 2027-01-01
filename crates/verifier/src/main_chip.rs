// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{ExtensionField, FieldOps, Rijndael8b as B8};
use binius_iop::channel::{IOPVerifierChannel, OracleSchedule, oracle_setup::OracleSetupChannel};
use binius_ip::channel::WordIPVerifierChannel;
use binius_math::BinarySubspace;

use super::error::Error;
use crate::{
	config::{B1, B128, LOG_WORDS_PER_ELEM},
	protocols::shift::{self, WiringEvalClaim, WiringInfo},
	reduction::{ReductionOutput, reduce_constraints, verify_public_eval},
	ring_switch,
};

/// Main-chip IOP sub-verifier for a single-instance constraint system.
///
/// Held by [`IOPVerifier::main`](crate::IOPVerifier::main), this struct verifies the main chip of
/// a composite system: it runs once, with its inout values treated as the public statement rather
/// than committed. Most users should use [`Verifier`](crate::Verifier) instead, which wraps
/// [`IOPVerifier`](crate::IOPVerifier) with a BaseFold compiler.
#[derive(Debug, Clone)]
pub struct MainIOPVerifier {
	constraint_system: ConstraintSystem,
	/// The constraint system's wiring matrix.
	wiring: WiringInfo,
}

impl MainIOPVerifier {
	/// Constructs a main-chip IOP verifier for a constraint system.
	///
	/// The constraint system must already be validated via [`ConstraintSystem::validate`].
	///
	/// # Panics
	///
	/// Panics if the wiring matrix's addresses do not fit; see [`WiringInfo::new`].
	pub fn new(constraint_system: ConstraintSystem) -> Self {
		let wiring = WiringInfo::new(&constraint_system, InoutSegment::Public);
		Self {
			constraint_system,
			wiring,
		}
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		&self.constraint_system
	}

	/// Consumes the IOP verifier and returns the inner constraint system.
	pub fn into_constraint_system(self) -> ConstraintSystem {
		self.constraint_system
	}

	/// Returns the wiring matrix, which a wiring claim is settled against.
	pub const fn wiring(&self) -> &WiringInfo {
		&self.wiring
	}

	/// Returns the number of field elements the committed trace words fill.
	pub const fn n_witness_elems(&self) -> usize {
		self.constraint_system
			.n_hidden_words(InoutSegment::Public)
			.div_ceil(1 << LOG_WORDS_PER_ELEM)
	}

	/// Returns the oracle schedule for the IOP channel.
	///
	/// This describes the oracles (the witness) that the prover commits to, grouped into the rounds
	/// they are committed in.
	///
	/// `is_zk` is the protocol-level zero-knowledge flag: in a ZK proof the witness oracle is
	/// masked, in a transparent proof it is not. The flag is taken per call so that a non-ZK
	/// oracle can still participate in a ZK protocol (e.g. indexed relation openings).
	///
	/// The schedule is derived by running [`Self::verify`] against an [`OracleSetupChannel`], which
	/// records each oracle received (via `recv_oracle`) without performing any real verification.
	/// This keeps the schedule automatically in lockstep with the `recv_oracle` calls in
	/// `verify`, rather than duplicating it here.
	pub fn oracle_schedule(&self, is_zk: bool) -> OracleSchedule {
		let mut channel = OracleSetupChannel::new(is_zk);
		// The setup channel carries concrete words, so the statement it verifies against is just
		// words — handing them through `observe_words` to get them back buys nothing.
		let inout = vec![Word::ZERO; self.constraint_system.n_inout];
		// The result is discarded: the setup channel performs no real verification (all `recv_*`
		// return zero, `assert_zero` is a no-op), so we only read back the recorded oracle
		// schedule. Its wiring claim goes with it, since discharging one records no oracle.
		let _ = self.verify(&inout, &mut channel);
		channel.into_oracle_schedule()
	}

	/// Verifies the main chip's sub-proof using an IOP channel.
	///
	/// This is the core single-instance verification logic, independent of the specific IOP
	/// compilation strategy. For most users, [`Verifier::verify`](crate::Verifier::verify) is the
	/// simpler interface.
	///
	/// `inout` is the statement as the channel carries it, which is what
	/// [`WordIPVerifierChannel::observe_words`] returns: the caller observes the concrete words and
	/// passes on what comes back. A channel that carries words as wires introduces them there, so
	/// the verification below reads the statement symbolically rather than as fixed data.
	///
	/// The reduction's wiring evaluation comes back as a [`WiringEvalClaim`] rather than being
	/// checked here, so the caller chooses how the constraint system is read: by computing the
	/// evaluation, or by any other argument that opens the claim.
	pub fn verify<Channel>(
		&self,
		inout: &[Channel::Word],
		channel: &mut Channel,
	) -> Result<WiringEvalClaim<'_, Channel::Elem>, Error>
	where
		Channel: IOPVerifierChannel<B128> + WordIPVerifierChannel<B128>,
		Channel::Elem: FieldOps<Scalar = B128> + From<B128>,
	{
		// The caller passes only the inout values. The constants are already part of the
		// constraint system, so restating them would be redundant — and a caller that restated
		// them wrongly would be describing a different system.
		if inout.len() != self.constraint_system.n_inout {
			return Err(Error::IncorrectPublicInputLength {
				expected: self.constraint_system.n_inout,
				actual: inout.len(),
			});
		}

		// The shift reduction reads the whole public segment, which is the constants followed by
		// the inout values — the order the value vector places them in. The constants are fixed by
		// the constraint system, so they lift into the channel's word type as themselves.
		let public = self
			.constraint_system
			.constants
			.iter()
			.map(|&word| Channel::Word::from(word))
			.chain(inout.iter().cloned())
			.collect::<Vec<_>>();

		let _verify_guard =
			tracing::info_span!("Verify", operation = "verify", perfetto_category = "operation")
				.entered();

		// Receive the trace oracle commitment via channel. The trace is the witness, so it is
		// witness-dependent (masked in a ZK proof).
		let trace_oracle = channel.recv_oracle(self.n_witness_elems(), true)?;

		// Reduce every constraint to one claim on the committed trace.
		let cs = self.constraint_system();
		// A single circuit has no instance coordinates, so `r_rho` is empty.
		let ReductionOutput {
			r_x,
			z_challenge,
			operand_claims,
			..
		} = reduce_constraints(cs, 0, channel)?;

		// Reduce the operand claims to one witness evaluation.
		let shift_output = {
			let _guard = tracing::info_span!(
				"[phase] Verify Shift Reduction",
				phase = "verify_shift_reduction",
				perfetto_category = "phase"
			)
			.entered();
			shift::verify::<B128, _>(
				cs.log_segment_words(InoutSegment::Public),
				&operand_claims,
				channel,
			)?
		};
		let shift::VerifyOutput {
			r_j,
			r_y,
			witness_eval,
			..
		} = &shift_output;

		// Tie in the public values, then close the shift reduction against them.
		let wiring = {
			let _guard = tracing::info_span!(
				"[phase] Verify Public Input",
				phase = "verify_public_input",
				perfetto_category = "phase"
			)
			.entered();
			let public_eval =
				verify_public_eval(cs, InoutSegment::Public, &public, r_j, r_y, channel)?;
			let shift_domain = BinarySubspace::<B8>::with_dim(Word::LOG_BITS).isomorphic::<B128>();
			shift::check_eval::<B128, _>(
				&self.wiring,
				public_eval,
				&r_x,
				&shift_domain,
				&z_challenge,
				&shift_output,
				channel,
			)?
		};

		// [phase] Ring-Switching + Verify PCS Opening
		let pcs_guard = tracing::info_span!(
			"[phase] Verify PCS Opening",
			phase = "verify_pcs_opening",
			perfetto_category = "phase"
		)
		.entered();

		// Ring-switching verification of the witness claim.
		// Without instance coordinates, the trace opens at `r_j || r_y`.
		let eval_point = [r_j.as_slice(), r_y].concat();
		let ring_switch::RingSwitchVerifyOutput {
			eq_r_double_prime,
			sumcheck_claim,
		} = ring_switch::verify(witness_eval.clone(), &eval_point, channel)?;

		let log_packing = <B128 as ExtensionField<B1>>::LOG_DEGREE;
		let eval_point_high = eval_point[log_packing..].to_vec();

		let n_witness_elems = self.n_witness_elems();
		let transparent = Box::new(move |point: &[Channel::Elem]| {
			ring_switch::eval_rs_eq(
				n_witness_elems,
				&eval_point_high,
				point,
				eq_r_double_prime.as_ref(),
			)
		});

		// Verify oracle relations (runs BaseFold internally and verifies the product check). The
		// intmul pushforward relation, when the IntMul reduction ran, was already queued inside
		// phase 5.
		channel.verify_oracle_relation(trace_oracle, transparent, sumcheck_claim)?;

		drop(pcs_guard);

		Ok(wiring)
	}
}

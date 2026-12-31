// Copyright 2026 The Binius Developers

//! Zero-knowledge proving configuration for Binius64 constraint systems.
//!
//! This module provides [`ZKProver`], which wraps the Binius64 IOP prover with a
//! Spartan-based zero-knowledge wrapper. The prover counterpart to
//! [`binius_verifier::zk_config::ZKVerifier`].

use std::{iter, marker::PhantomData, sync::Arc};

use binius_alloc::BufferPool;
use binius_compute_fast::FastCompute;
use binius_core::constraint_system::{
	InoutSegment,
	m4::{ConstraintSystemM4, WitnessM4},
};
use binius_field::{Ghash128b as B128, PackedField};
use binius_hash_prover::ParallelHashSuite;
use binius_iop_prover::basefold::compiler::BaseFoldProverCompiler;
use binius_ip::channel::WordIPVerifierChannel;
use binius_math::ntt::{NeighborsLastMultiThread, domain_context::GaoMateerPreExpanded};
use binius_spartan_frontend::constraint_system::WitnessLayout;
use binius_spartan_prover::wrapper::{ReplayChannel, ZKWrappedProverChannel};
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};
use binius_utils::{DeserializeBytes, SerializeBytes, serialization::SerializationError};
use binius_verifier::{IOPVerifier, zk_config::ZKVerifier};
use bytes::{Buf, BufMut};
use digest::Output;
use rand::CryptoRng;

use crate::{
	ChipIOPProver, IOPProver, protocols::shift::KeyCollection, prove::build_key_collections,
};

type ProverNTT<F> = NeighborsLastMultiThread<GaoMateerPreExpanded<F>>;

const SERIALIZATION_VERSION: u32 = 2;

/// Zero-knowledge prover for Binius64 constraint systems.
///
/// Wraps [`IOPProver`] with a Spartan-based ZK wrapper. Call [`Self::setup`] with
/// a [`ZKVerifier`], then [`Self::prove`] with witness data and a proof transcript.
///
/// See [`IOPVerifier`] for what a composite proof does and does not establish.
pub struct ZKProver<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
{
	/// Shared with the verifier via an `Arc`, kept for [`SerializeBytes`].
	constraint_system: Arc<ConstraintSystemM4>,
	inner_iop_prover: IOPProver,
	inner_iop_verifier: IOPVerifier,
	outer_iop_prover: binius_spartan_prover::IOPProver<B128>,
	/// Shared with the verifier via an `Arc`, not owned outright.
	/// Setup skips deep-cloning the layout, and each `prove` shares it with a reference-count
	/// bump.
	outer_layout: Arc<WitnessLayout<B128>>,
	basefold_compiler: BaseFoldProverCompiler<P, ProverNTT<B128>>,
	/// The pool that recycles this prover's working buffers. It lives for the prover's lifetime,
	/// so blocks freed by one `prove` call are reused by the next. The inner IOP proof and the
	/// outer wrapper proof share it, since they run sequentially.
	pool: BufferPool,
	/// The prover creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<P, H> ZKProver<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
	Output<H::LeafHash>: SerializeBytes,
{
	/// Constructs a ZK prover from a [`ZKVerifier`].
	pub fn setup(zk_verifier: &ZKVerifier<H>) -> Result<Self, Error> {
		let key_collections = {
			let _guard = tracing::debug_span!("Build key collections").entered();
			build_key_collections(zk_verifier.inner_iop_verifier())
		};
		Self::setup_with_key_collections(zk_verifier, key_collections)
	}

	/// Constructs a ZK prover from a verifier and prebuilt [`KeyCollection`]s (main first, then
	/// chips in ID order), skipping the dominant key-collection build. Private: external callers
	/// use [`Self::setup`], or [`DeserializeBytes::deserialize`] to reuse a serialized prover.
	fn setup_with_key_collections(
		zk_verifier: &ZKVerifier<H>,
		key_collections: Vec<KeyCollection>,
	) -> Result<Self, Error> {
		let constraint_system = zk_verifier.constraint_system_arc();

		// Build the inner IOPProver.
		let inner_iop_verifier = zk_verifier.inner_iop_verifier().clone();
		let inner_iop_prover =
			IOPProver::with_key_collections(&inner_iop_verifier, key_collections);

		// Reuse the padded outer constraint system and layout the verifier already built.
		//
		// Invariant: the verifier builds, pads, and lays out the wrapper circuit once.
		// - It keeps that result for its own verification.
		// - The prover's outer circuit is identical to it.
		// - Reusing the result skips a redundant rebuild.
		//
		// The layout is shared via `Arc`, so the prover and verifier hold one allocation, not two.
		let outer_cs = zk_verifier.outer_iop_verifier().constraint_system().clone();
		let outer_layout = zk_verifier.outer_layout_arc();
		let outer_iop_prover = binius_spartan_prover::IOPProver::new(outer_cs);

		// Build the BaseFold prover compiler from the verifier compiler.
		let log_domain_size = zk_verifier.basefold_compiler().max_log_domain_size();
		let domain_context = {
			let _guard = tracing::debug_span!("Precompute NTT domain").entered();
			GaoMateerPreExpanded::generate(log_domain_size)
		};
		let log_num_shares = binius_utils::rayon::current_num_threads().ilog2() as usize;
		let ntt = NeighborsLastMultiThread::new(domain_context, log_num_shares);
		let basefold_compiler =
			BaseFoldProverCompiler::from_verifier_compiler(zk_verifier.basefold_compiler(), ntt);

		Ok(Self {
			constraint_system,
			inner_iop_prover,
			inner_iop_verifier,
			outer_iop_prover,
			outer_layout,
			basefold_compiler,
			pool: BufferPool::new(),
			_hash_marker: PhantomData,
		})
	}

	/// Returns a reference to the inner composite IOP prover.
	pub const fn inner_iop_prover(&self) -> &IOPProver {
		&self.inner_iop_prover
	}

	/// Generates a ZK proof for a composite witness.
	///
	/// ## Preconditions
	/// * `witness` holds one table per chip of the system this prover was built for
	/// * `witness` satisfies every sub-system's constraints
	///
	/// # Panics
	///
	/// Panics if either precondition is violated: a wrong table count fails the inner prover's
	/// length check, and an unsatisfied witness fails outer witness generation during replay.
	pub fn prove<Challenger_: Challenger>(
		&self,
		witness: &WitnessM4,
		mut rng: impl CryptoRng,
		transcript: &mut ProverTranscript<Challenger_>,
	) -> Result<(), Error> {
		// The replay closure captures the main chip's public words as a borrowed slice.
		let inout_words = witness.main.inout();

		// Working buffers for this proof are drawn from the prover's pool, recycling blocks freed
		// by earlier proofs. The inner IOP proof and the outer wrapper proof (run inside
		// `finish`) share it via the `A = &BufferPool` allocator.
		let compute = FastCompute::<P, _>::with_allocator(&self.pool);

		// Create BaseFold prover channel and wrap with outer prover.
		let basefold_channel = self
			.basefold_compiler
			.create_channel_from_transcript::<H, Challenger_, _, _>(
				transcript,
				&mut rng,
				compute.alloc(),
			);
		let mut wrapped_channel = ZKWrappedProverChannel::new(
			basefold_channel,
			&self.outer_iop_prover,
			Arc::clone(&self.outer_layout),
			compute.alloc_ref(),
			&mut rng,
			{
				let inner_iop_verifier = &self.inner_iop_verifier;
				move |replay_channel: &mut ReplayChannel<B128>| {
					// A faithful replay of the verifier's call sequence, which observes the
					// statement before delegating.
					let inout = replay_channel.observe_words(inout_words);
					// The wiring claims are dropped, as they are in the symbolic build: the
					// verifier checks each over the public segment, outside the wrapper circuit,
					// so there is nothing here to fill.
					let _ = inner_iop_verifier
						.verify(&inout, replay_channel)
						.expect("replay verification should not fail");
				}
			},
		);

		// Run the inner IOP proof through the wrapped channel.
		{
			let main_cs = self.inner_iop_prover.main().constraint_system();
			let _scope = tracing::debug_span!(
				"Binius64",
				n_hidden_words = main_cs.n_hidden_words(InoutSegment::Public),
				n_bitand = main_cs.and_constraints.len(),
				n_intmul = main_cs.imul_constraints.len(),
			)
			.entered();

			self.inner_iop_prover
				.prove::<P, _, _>(witness, &mut wrapped_channel, &compute)?;
		}

		// Finish runs the outer spartan proof.
		{
			let outer_cs = self.outer_iop_prover.constraint_system();
			let _scope = tracing::debug_span!(
				"ZK Wrapper",
				n_witness = outer_cs.n_private(),
				n_constraints = outer_cs.mul_constraints().len(),
			)
			.entered();

			wrapped_channel.finish(rng)?;
		}

		Ok(())
	}

	/// Generates a ZK signature of knowledge over `message`.
	///
	/// Binds `message` into the transcript before any other data, then runs the ordinary
	/// [`Self::prove`] logic. See [`binius_verifier::signature`] for details.
	///
	/// ## Preconditions
	/// * `witness` holds one table per chip of the system this prover was built for
	/// * `witness` satisfies every sub-system's constraints
	///
	/// # Panics
	///
	/// Panics if either precondition is violated; see [`Self::prove`].
	pub fn prove_sig<Challenger_: Challenger>(
		&self,
		witness: &WitnessM4,
		message: &[u8],
		rng: impl CryptoRng,
		transcript: &mut ProverTranscript<Challenger_>,
	) -> Result<(), Error> {
		binius_verifier::signature::observe_message::<H, _>(&mut transcript.observe(), message);
		self.prove(witness, rng, transcript)
	}
}

/// Serializes the seed a [`ZKProver`] is built from — composite constraint system, `log_inv_rate`,
/// and the prebuilt [`KeyCollection`]s (main first, then chips in ID order). On
/// [`DeserializeBytes::deserialize`] the key collections (the dominant setup cost) are reused
/// as-is while the cheaper derived state is recomputed.
impl<P, H> SerializeBytes for ZKProver<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
	Output<H::LeafHash>: SerializeBytes + DeserializeBytes,
{
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		SERIALIZATION_VERSION.serialize(&mut write_buf)?;
		self.constraint_system.as_ref().serialize(&mut write_buf)?;
		self.basefold_compiler
			.fri_params()
			.rs_code()
			.log_inv_rate()
			.serialize(&mut write_buf)?;
		let key_collections = iter::once(self.inner_iop_prover.main().key_collection())
			.chain(
				self.inner_iop_prover
					.chips()
					.iter()
					.map(ChipIOPProver::key_collection),
			)
			.collect::<Vec<_>>();
		key_collections.serialize(write_buf)
	}
}

impl<P, H> DeserializeBytes for ZKProver<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
	Output<H::LeafHash>: SerializeBytes + DeserializeBytes,
{
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError> {
		let version = u32::deserialize(&mut read_buf)?;
		if version != SERIALIZATION_VERSION {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKProver::version",
			});
		}
		let constraint_system = ConstraintSystemM4::deserialize(&mut read_buf)?;
		let log_inv_rate = usize::deserialize(&mut read_buf)?;
		let key_collections = Vec::<KeyCollection>::deserialize(&mut read_buf)?;
		let zk_verifier = ZKVerifier::setup(&constraint_system, log_inv_rate)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKProver" })?;
		if key_collections.len() != 1 + zk_verifier.inner_iop_verifier().chips().len() {
			return Err(SerializationError::InvalidConstruction { name: "ZKProver" });
		}
		Self::setup_with_key_collections(&zk_verifier, key_collections)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKProver" })
	}
}

/// Error type for ZK proving.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("inner proving error: {0}")]
	InnerProving(#[from] crate::error::Error),
	#[error("outer proving error: {0}")]
	OuterProving(#[from] binius_spartan_prover::Error),
}

#[cfg(test)]
mod tests {
	use std::iter;

	use binius_core::{
		ValueTable, Word,
		constraint_system::{
			ZeroConstraint,
			m4::{ConstraintSystemM4, WitnessM4},
		},
	};
	use binius_field::arch::OptimalPackedB128;
	use binius_frontend::{CircuitBuilder, Options, hints::Hint};
	use binius_hash::StdHashSuite;
	use binius_verifier::config::StdChallenger;
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;
	use crate::test_utils::{Crc64ChipCircuit, crc64_chip_circuit, crc64_iso_reference};

	type P = OptimalPackedB128;

	const LOG_INV_RATE: usize = 1;
	const MESSAGE: [u64; 4] = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0, u64::MAX];

	fn crc64_fixture() -> (Crc64ChipCircuit, ConstraintSystemM4, WitnessM4) {
		let c = crc64_chip_circuit(MESSAGE.len());
		let cs = c.circuit.to_constraint_system();
		let witness = c
			.circuit
			.generate_witness(|filler| {
				for (&wire, &word) in iter::zip(&c.input, &MESSAGE) {
					filler[wire] = Word(word);
				}
			})
			.unwrap();

		let output = c.circuit.main.circuit.witness_index(c.output);
		assert_eq!(witness.main[output], Word(crc64_iso_reference(&MESSAGE)));
		witness.verify(&cs).unwrap();

		(c, cs, witness)
	}

	#[test]
	fn composite_zk_round_trip_and_serialization() {
		let (_, cs, witness) = crc64_fixture();

		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::setup(&zk_verifier).unwrap();

		// Verify every inner and outer oracle is marked ZK in the combined compiler schedule.
		assert!(
			zk_verifier
				.basefold_compiler()
				.oracle_schedule()
				.specs()
				.iter()
				.all(|spec| spec.is_zk)
		);

		// Direct prove/verify round-trip.
		let mut rng = StdRng::seed_from_u64(0);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, &mut rng, &mut prover_transcript)
			.unwrap();

		let mut verifier_transcript = prover_transcript.into_verifier();
		zk_verifier
			.verify(witness.main.inout(), &mut verifier_transcript)
			.unwrap();
		verifier_transcript.finalize().unwrap();

		// Round-trip both halves through serialization and prove/verify again.
		let mut prover_bytes = Vec::new();
		zk_prover.serialize(&mut prover_bytes).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::deserialize(prover_bytes.as_slice()).unwrap();

		let mut verifier_bytes = Vec::new();
		zk_verifier.serialize(&mut verifier_bytes).unwrap();
		let zk_verifier =
			ZKVerifier::<StdHashSuite>::deserialize(verifier_bytes.as_slice()).unwrap();

		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, &mut rng, &mut prover_transcript)
			.unwrap();

		let mut verifier_transcript = prover_transcript.into_verifier();
		zk_verifier
			.verify(witness.main.inout(), &mut verifier_transcript)
			.unwrap();
		verifier_transcript.finalize().unwrap();
	}

	/// A chip carrying IMUL constraints commits two oracles (trace + logup* pushforward); both must
	/// be masked and open cleanly under ZK.
	#[test]
	fn composite_zk_round_trip_with_imul_chip() {
		struct MulHint;
		impl Hint for MulHint {
			const NAME: &'static str = "mul64";
			fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
				(2, 2)
			}
			fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
				let prod = inputs[0].as_u64() as u128 * inputs[1].as_u64() as u128;
				outputs[0] = Word((prod >> 64) as u64);
				outputs[1] = Word(prod as u64);
			}
		}

		let chip_builder = CircuitBuilder::new();
		let a = chip_builder.add_inout();
		let b = chip_builder.add_inout();
		let (hi, lo) = chip_builder.imul(a, b);
		chip_builder.mark_inout(hi);
		chip_builder.mark_inout(lo);
		let chip_circuit = chip_builder.build_m4();

		let builder = CircuitBuilder::new();
		let chip = builder.add_chip(chip_circuit);
		let xs = [builder.add_inout(), builder.add_inout()];
		let ys = [builder.add_inout(), builder.add_inout()];
		for (&x, &y) in iter::zip(&xs, &ys) {
			let out = builder.call_hint(MulHint, &[], &[x, y]);
			builder.call_chip(chip, &[x, y, out[0], out[1]]);
			builder.mark_inout(out[0]);
			builder.mark_inout(out[1]);
		}
		let circuit = builder.build_m4();
		let cs = circuit.to_constraint_system();
		assert!(!cs.chips[0].0.cs.imul_constraints.is_empty(), "chip must emit IMUL constraints");

		let witness = circuit
			.generate_witness(|filler| {
				filler[xs[0]] = Word(0x1234_5678_9abc_def0);
				filler[ys[0]] = Word(0x0fed_cba9_8765_4321);
				filler[xs[1]] = Word(u64::MAX);
				filler[ys[1]] = Word(0xdead_beef_cafe_babe);
			})
			.unwrap();
		witness.verify(&cs).unwrap();

		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::setup(&zk_verifier).unwrap();

		let mut rng = StdRng::seed_from_u64(0);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, &mut rng, &mut prover_transcript)
			.unwrap();

		let mut verifier_transcript = prover_transcript.into_verifier();
		zk_verifier
			.verify(witness.main.inout(), &mut verifier_transcript)
			.unwrap();
		verifier_transcript.finalize().unwrap();
	}

	/// Flipping a bit in a chip's committed table breaks the chip's constraints while leaving main
	/// untouched. Under ZK, the prover's replay of the inner verifier catches the unsatisfied
	/// chip assertion when building the outer Spartan witness.
	#[test]
	#[should_panic(expected = "outer witness generation should not fail")]
	fn a_chip_instance_that_breaks_its_constraints_is_rejected_on_prove() {
		let (_, cs, mut witness) = crc64_fixture();
		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::setup(&zk_verifier).unwrap();

		let table = &witness.tables[0];
		let mut words = table.as_words().to_vec();
		words[0] = Word(words[0].as_u64() ^ 1);
		witness.tables[0] =
			ValueTable::from_hidden_words(table.layout().clone(), table.log_instances(), words);

		let mut rng = StdRng::seed_from_u64(0);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		let _ = zk_prover.prove(&witness, &mut rng, &mut prover_transcript);
	}

	/// A proof whose chip witness satisfies a weaker constraint system (`x ^ y ^ z = 0`) must be
	/// rejected by a ZK verifier enforcing a different chip constraint of the same shape
	/// (`x ^ y = 0`). Both systems share the identical outer Spartan wrapper circuit and main chip,
	/// so outer verification and main's wiring claim pass; only the chip's `WiringEvalClaim`
	/// discharge in `ZKVerifier::verify` catches the violation.
	#[test]
	fn a_chip_constraint_violation_is_rejected_by_zk_verifier() {
		struct XorHint;
		impl Hint for XorHint {
			const NAME: &'static str = "xor64";
			fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
				(2, 1)
			}
			fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
				outputs[0] = inputs[0] ^ inputs[1];
			}
		}

		// Gate fusion off so `bxor` lowers to a ZERO constraint with a droppable term.
		let mut opts = Options::default();
		opts.enable_gate_fusion = false;
		let chip_builder = CircuitBuilder::with_opts(opts);
		let a = chip_builder.add_inout();
		let b = chip_builder.add_inout();
		let c = chip_builder.bxor(a, b);
		chip_builder.mark_inout(c);
		let chip_circuit = chip_builder.build_m4();

		let builder = CircuitBuilder::new();
		let chip = builder.add_chip(chip_circuit);
		let x = builder.add_inout();
		let y = builder.add_inout();
		let z = builder.call_hint(XorHint, &[], &[x, y])[0];
		builder.call_chip(chip, &[x, y, z]);
		builder.mark_inout(z);
		let circuit = builder.build_m4();

		let cs_prover = circuit.to_constraint_system();
		let witness = circuit
			.generate_witness(|filler| {
				filler[x] = Word(0x0123_4567_89ab_cdef);
				filler[y] = Word(0xfedc_ba98_7654_3210);
			})
			.unwrap();
		witness.verify(&cs_prover).unwrap();

		// Mutate chip 0's ZERO constraint (`a ^ b ^ c = 0` -> `a ^ b = 0`): same counts and layout,
		// so the outer Spartan circuit is identical, but the witness violates chip 0's constraints.
		let mut cs_verifier = cs_prover.clone();
		let victim = cs_verifier.chips[0]
			.0
			.cs
			.zero_constraints
			.iter()
			.position(|c| c.val().len() > 2)
			.expect("chip must emit a ZERO constraint with a droppable term");
		let mut terms = cs_verifier.chips[0].0.cs.zero_constraints[victim]
			.val()
			.clone();
		terms.pop();
		cs_verifier.chips[0].0.cs.zero_constraints[victim] = ZeroConstraint::new(terms);
		cs_verifier.validate().unwrap();
		assert!(witness.verify(&cs_verifier).is_err());

		// Honest prover proves against `cs_prover` (produces a valid outer Spartan proof).
		let prover_verifier = ZKVerifier::<StdHashSuite>::setup(&cs_prover, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::setup(&prover_verifier).unwrap();

		let mut rng = StdRng::seed_from_u64(0);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		zk_prover
			.prove(&witness, &mut rng, &mut prover_transcript)
			.unwrap();

		// Verifier for `cs_verifier` must reject the proof on chip 0's wiring claim.
		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(&cs_verifier, LOG_INV_RATE).unwrap();
		let mut verifier_transcript = prover_transcript.into_verifier();
		assert!(
			zk_verifier
				.verify(witness.main.inout(), &mut verifier_transcript)
				.is_err(),
			"a chip instance violating the verifier's chip constraints must not verify under ZK"
		);
	}

	#[test]
	fn zk_serialization_rejects_wrong_version_and_mismatched_key_count() {
		let (_, cs, _) = crc64_fixture();
		let zk_verifier = ZKVerifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let zk_prover = ZKProver::<P, StdHashSuite>::setup(&zk_verifier).unwrap();

		// Wrong version on ZKVerifier (v1 bytes from the old format).
		let mut bad_version = Vec::new();
		1u32.serialize(&mut bad_version).unwrap();
		assert!(matches!(
			ZKVerifier::<StdHashSuite>::deserialize(bad_version.as_slice()),
			Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::version",
			})
		));

		// Wrong version on ZKProver.
		assert!(matches!(
			ZKProver::<P, StdHashSuite>::deserialize(bad_version.as_slice()),
			Err(SerializationError::InvalidConstruction {
				name: "ZKProver::version",
			})
		));

		// Valid version + ConstraintSystemM4 + log_inv_rate, but only 1 KeyCollection for a system
		// with 1 chip (needs 2). Must return an error rather than panicking.
		let mut bad_keys = Vec::new();
		SERIALIZATION_VERSION.serialize(&mut bad_keys).unwrap();
		cs.serialize(&mut bad_keys).unwrap();
		LOG_INV_RATE.serialize(&mut bad_keys).unwrap();
		vec![zk_prover.inner_iop_prover().main().key_collection()]
			.serialize(&mut bad_keys)
			.unwrap();
		assert!(matches!(
			ZKProver::<P, StdHashSuite>::deserialize(bad_keys.as_slice()),
			Err(SerializationError::InvalidConstruction { name: "ZKProver" })
		));
	}
}

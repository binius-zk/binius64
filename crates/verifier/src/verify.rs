// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! Verifying a whole [`ConstraintSystemM4`]: the main chip and every numbered chip.

use std::{iter, marker::PhantomData, sync::Arc};

use binius_core::{
	Word,
	constraint_system::{InoutSegment, m4::ConstraintSystemM4},
};
use binius_field::FieldOps;
use binius_hash::HashSuite;
use binius_iop::{
	basefold::compiler::BaseFoldVerifierCompiler,
	channel::{IOPVerifierChannel, OracleSchedule},
	fri::{FRIParams, calculate_n_test_queries},
};
use binius_ip::channel::WordIPVerifierChannel;
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::{DeserializeBytes, checked_arithmetics::log2_ceil_usize};
use digest::Output;

use crate::{
	Error, MainIOPVerifier,
	chip::{ChipIOPVerifier, Scheme},
	commit::BatchCommitLayout,
	config::B128,
	protocols::shift::WiringEvalClaim,
};

pub const SECURITY_BITS: usize = 96;

/// IOP verifier for a composite system.
///
/// The main chip runs once, so it is verified by [`MainIOPVerifier`]: its inout values are the
/// statement, known to the verifier and not committed. Each numbered chip runs once per call that
/// reaches it, so it is verified by the data-parallel [`ChipIOPVerifier`] over a batch of
/// instances, with its inout values committed alongside the private ones.
///
/// The sub-proofs share one channel, and so one Fiat-Shamir transcript and one combined FRI
/// opening. They are otherwise independent: no claim crosses between them.
///
/// ## What a composite proof does not prove
///
/// Chip calls are unconstrained. A proof therefore establishes that main's constraints hold and
/// that each chip's constraints hold on its own committed instances — it does *not* establish that
/// the instances are the ones main's calls asked for, nor that they were called at all.
/// [`ConstraintSystemM4::verify`] checks strictly more than this argument does. Constraining chip
/// calls is future work.
#[derive(Debug, Clone)]
pub struct IOPVerifier {
	/// The verifier for the main chip, which runs once.
	main: MainIOPVerifier,
	/// The verifier for each numbered chip's batch of instances, indexed by chip ID.
	chips: Vec<ChipIOPVerifier>,
}

impl IOPVerifier {
	/// Builds the sub-verifiers for a validated composite system.
	///
	/// A chip's instance count is not carried by the system: it is derived from the chip's active
	/// count, rounded up to a power of two. Witness generation derives it the same way, which is
	/// what holds the committed batch and the oracle to one size.
	pub fn new(cs: &ConstraintSystemM4) -> Self {
		// The main chip's inout values are the statement, so its public segment spans the
		// constants and the inout values both.
		let main = MainIOPVerifier::new(cs.main.cs.clone());

		let chips = cs
			.chips
			.iter()
			.map(|(chip, n_active)| {
				let log_instances = log2_ceil_usize(*n_active);
				let layout = BatchCommitLayout::for_constraint_system(&chip.cs, log_instances);
				ChipIOPVerifier::new(chip.cs.clone(), layout)
			})
			.collect();

		Self { main, chips }
	}

	/// The verifier for the main chip.
	pub const fn main(&self) -> &MainIOPVerifier {
		&self.main
	}

	/// The verifiers for the numbered chips, indexed by chip ID.
	pub fn chips(&self) -> &[ChipIOPVerifier] {
		&self.chips
	}

	/// Returns the oracles the prover commits to over the whole system, grouped into rounds.
	///
	/// Each sub-verifier derives its own schedule by replaying its verification against an
	/// [`OracleSetupChannel`](binius_iop::channel::oracle_setup::OracleSetupChannel), so no list is
	/// hand-maintained. Concatenating their rounds in the order [`Self::verify`] runs the
	/// sub-proofs gives the sequence one composite proof commits. A round never spans two
	/// sub-proofs, which at worst commits one more round oracle than a single replay would.
	///
	/// The schedules come from the sub-verifiers rather than from one replay of [`Self::verify`]
	/// because a replay stops at the first sub-proof that errors, and the Binius64 verifier's own
	/// replay tolerates such an error rather than reporting it. Composing the replays would
	/// therefore silently truncate the list, and the FRI parameters derived from it would be sized
	/// for only part of the system.
	///
	/// `is_zk` is the protocol-level zero-knowledge flag: in a ZK proof witness-dependent oracles
	/// across main and every chip are masked, in a transparent proof they are not.
	pub fn oracle_schedule(&self, is_zk: bool) -> OracleSchedule {
		let schedules = iter::once(self.main.oracle_schedule(is_zk))
			.chain(self.chips.iter().map(|chip| chip.oracle_schedule(is_zk)))
			.collect::<Vec<_>>();
		OracleSchedule::from_rounds(
			schedules
				.iter()
				.flat_map(|schedule| schedule.rounds().map(|round| round.iter().copied())),
		)
	}

	/// Verifies one composite proof using an IOP channel.
	///
	/// The sub-proofs run on one channel in one fixed order — the main chip, then the chips in ID
	/// order — which the prover must match exactly, since one channel is one Fiat-Shamir
	/// transcript. It is the order [`ConstraintSystemM4::verify`] and witness generation walk the
	/// system in.
	///
	/// `inout` is the main chip's statement as the channel carries it, which is what
	/// [`WordIPVerifierChannel::observe_words`] returns. The chips have no statement: their inout
	/// values are committed.
	///
	/// Each sub-proof leaves a wiring claim against its own constraint system. They come back in
	/// sub-proof order, main chip first, for the caller to discharge.
	///
	/// # Errors
	///
	/// Returns an error if any sub-proof fails.
	pub fn verify<Channel>(
		&self,
		inout: &[Channel::Word],
		channel: &mut Channel,
	) -> Result<Vec<WiringEvalClaim<'_, Channel::Elem>>, Error>
	where
		Channel: IOPVerifierChannel<B128> + WordIPVerifierChannel<B128>,
		Channel::Elem: FieldOps<Scalar = B128> + From<B128>,
	{
		let mut claims = vec![self.main.verify(inout, channel)?];
		for chip in &self.chips {
			claims.push(chip.verify_chip(channel)?);
		}
		Ok(claims)
	}
}

/// Verifies a proof of a composite system.
///
/// One-time setup fixes the sub-verifiers and the FRI parameters; a later verification checks one
/// proof against them. The prover is built from this verifier, so both sides share one set of FRI
/// parameters.
///
/// See [`IOPVerifier`] for what a composite proof does and does not establish.
///
/// `H` is the hash suite the Merkle commitments and the transcript channel use. One composite
/// proof commits every sub-system on one channel, so one suite covers the whole system.
#[derive(Clone)]
pub struct Verifier<H: HashSuite> {
	/// The composite constraint system this verifier checks against.
	constraint_system: Arc<ConstraintSystemM4>,
	/// The IOP verifier, holding the sub-verifier for every sub-system.
	iop_verifier: IOPVerifier,
	/// The precomputed BaseFold verifier, holding the FRI parameters.
	iop_compiler: BaseFoldVerifierCompiler<B128>,
	/// The verifier creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<H> Verifier<H>
where
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	/// Builds the verifier for a composite system at the given code rate.
	///
	/// # Arguments
	///
	/// - `cs`: the composite constraint system.
	/// - `log_inv_rate`: base-2 logarithm of the inverse Reed-Solomon rate.
	///
	/// # Errors
	///
	/// Returns an error if the constraint system is invalid.
	pub fn setup(cs: &ConstraintSystemM4, log_inv_rate: usize) -> Result<Self, Error> {
		cs.validate()?;

		let iop_verifier = IOPVerifier::new(cs);

		// One channel commits every sub-system's oracles into one codeword, and sizing that
		// codeword is the compiler's job: it batches the specs over all of them. So nothing here
		// needs to know which sub-system commits the longest oracle.
		let oracle_schedule = iop_verifier.oracle_schedule(false);

		// The query count is fixed by the rate and the soundness target.
		let n_test_queries = calculate_n_test_queries(SECURITY_BITS, log_inv_rate);

		let iop_compiler = BaseFoldVerifierCompiler::new(
			&Scheme::<H>::new(),
			oracle_schedule,
			log_inv_rate,
			n_test_queries,
		);

		Ok(Self {
			constraint_system: Arc::new(cs.clone()),
			iop_verifier,
			iop_compiler,
			_hash_marker: PhantomData,
		})
	}

	/// Returns the composite constraint system.
	pub fn constraint_system(&self) -> &ConstraintSystemM4 {
		&self.constraint_system
	}

	/// Returns a reference to the IOP verifier.
	///
	/// The prover clones this to build its matching `IOPProver`.
	pub const fn iop_verifier(&self) -> &IOPVerifier {
		&self.iop_verifier
	}

	/// The precomputed BaseFold verifier compiler.
	///
	/// The prover reuses it so both sides share one set of FRI parameters.
	pub const fn iop_compiler(&self) -> &BaseFoldVerifierCompiler<B128> {
		&self.iop_compiler
	}

	/// Returns the chosen FRI parameters.
	pub const fn fri_params(&self) -> &FRIParams<B128> {
		self.iop_compiler.fri_params()
	}

	/// Verifies one composite proof against the main chip's statement.
	///
	/// Creates the IOP channel from the transcript, observes the statement, delegates to
	/// [`IOPVerifier::verify`], then finishes the channel with the combined FRI opening.
	///
	/// The observation is this wrapper's step because it is the one place the protocol handles
	/// concrete words; what it returns is what the IOP verifies against.
	///
	/// # Errors
	///
	/// Returns an error if any sub-proof or the combined opening fails.
	pub fn verify<Challenger_>(
		&self,
		inout: &[Word],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error>
	where
		Challenger_: Challenger,
	{
		let main_cs = self.iop_verifier.main().constraint_system();
		// Span attributes report the main chip's counts.
		let _verify_scope = tracing::info_span!(
			"Verify",
			n_hidden_words = main_cs.n_hidden_words(InoutSegment::Public),
			n_bitand = main_cs.and_constraints.len(),
			n_intmul = main_cs.imul_constraints.len(),
		)
		.entered();

		let mut channel = self
			.iop_compiler
			.create_channel_from_transcript::<H, Challenger_, _>(transcript);
		let inout = channel.observe_words(inout);
		for claim in self.iop_verifier.verify(&inout, &mut channel)? {
			claim.check_native()?;
		}
		channel.finish()?;

		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use binius_frontend::{CircuitBuilder, CircuitM4, Wire, hints::Hint};
	use binius_hash::StdHashSuite;

	use super::*;

	/// The number of rounds the chip's mixing loop runs, which is what makes it much larger than
	/// the main chip that calls it.
	const N_ROUNDS: u32 = 64;

	/// Mixes two words into one, in the same rounds the chip's gates run.
	fn mix(a: u64, b: u64) -> u64 {
		(0..N_ROUNDS).fold(a, |acc, i| acc.rotate_left(1) ^ (b >> i))
	}

	/// The mixed word, which main takes on trust and the chip call constrains.
	struct Mix;

	impl Hint for Mix {
		const NAME: &'static str = "mix";

		fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
			(2, 1)
		}

		fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
			outputs[0] = Word(mix(inputs[0].as_u64(), inputs[1].as_u64()));
		}
	}

	/// A chip mixing two inout words into a third, promoted one.
	fn mix_chip() -> CircuitM4 {
		let builder = CircuitBuilder::new();
		let a = builder.add_inout();
		let b = builder.add_inout();
		let mut acc = a;
		for i in 0..N_ROUNDS {
			acc = builder.bxor(builder.rotl(acc, 1), builder.shr(b, i));
		}
		builder.mark_inout(acc);
		builder.build_m4()
	}

	/// A composite system whose main chip is far smaller than the chip it calls.
	///
	/// Main computes nothing: it takes each mixed word from a hint and calls the chip to constrain
	/// it. That asymmetry is the point — the two sub-systems commit oracles of different sizes, so
	/// a setup that sized the code off either one alone would be visibly wrong.
	fn composite_system(n_calls: usize) -> ConstraintSystemM4 {
		let builder = CircuitBuilder::new();
		let chip = builder.add_chip(mix_chip());

		let inputs: Vec<Wire> = (0..n_calls).map(|_| builder.add_inout()).collect();
		let mut acc = builder.add_constant_64(1);
		for &word in &inputs {
			let next = builder.call_hint(Mix, &[], &[acc, word])[0];
			builder.call_chip(chip, &[acc, word, next]);
			acc = next;
		}
		builder.mark_inout(acc);

		builder.build_m4().to_constraint_system()
	}

	#[test]
	fn setup_covers_every_sub_system() {
		let cs = composite_system(4);
		let verifier = Verifier::<StdHashSuite>::setup(&cs, 1).unwrap();
		let iop_verifier = verifier.iop_verifier();

		// The verifier retains the composite constraint system it was set up for.
		assert_eq!(verifier.constraint_system().chips.len(), cs.chips.len());

		// One sub-verifier per chip, alongside main's.
		assert_eq!(iop_verifier.chips().len(), cs.chips.len());

		// Four calls reach the one chip, so its batch holds four instances.
		assert_eq!(iop_verifier.chips()[0].layout().log_instances, 2);

		// The composite list is main's specs followed by each chip's, so nothing is dropped or
		// duplicated.
		let expected = iop_verifier.main().oracle_schedule(false).specs().len()
			+ iop_verifier
				.chips()
				.iter()
				.map(|chip| chip.oracle_schedule(false).specs().len())
				.sum::<usize>();
		assert_eq!(iop_verifier.oracle_schedule(false).specs().len(), expected);
	}

	#[test]
	fn oracle_schedule_passes_is_zk_to_every_sub_system() {
		let cs = composite_system(4);
		let iop_verifier = IOPVerifier::new(&cs);

		let transparent = iop_verifier.oracle_schedule(false);
		assert!(!transparent.specs().is_empty());
		assert!(transparent.specs().iter().all(|spec| !spec.is_zk));

		let zk = iop_verifier.oracle_schedule(true);
		assert_eq!(zk.specs().len(), transparent.specs().len());
		assert!(zk.specs().iter().all(|spec| spec.is_zk));

		let chip_zk = iop_verifier.chips()[0].oracle_schedule(true);
		assert!(!chip_zk.specs().is_empty());
		assert!(chip_zk.specs().iter().all(|spec| spec.is_zk));
	}

	#[test]
	fn the_code_holds_every_sub_system() {
		let log_inv_rate = 1;
		let cs = composite_system(4);
		let verifier = Verifier::<StdHashSuite>::setup(&cs, log_inv_rate).unwrap();

		// The codeword encodes every oracle, so it is at least the encoding of the longest one. A
		// setup that had handed the compiler one sub-system's specs would fall short of this.
		let schedule = verifier.iop_verifier().oracle_schedule(false);
		let log_max_msg_len = schedule
			.specs()
			.iter()
			.map(|spec| spec.log_msg_len())
			.max()
			.unwrap();
		let cloned = verifier.clone();
		assert_eq!(cloned.constraint_system().chips.len(), cs.chips.len());
		assert_eq!(cloned.fri_params().log_len(), verifier.fri_params().log_len());
		assert!(verifier.fri_params().log_len() >= log_max_msg_len + log_inv_rate);

		// The fixture is only worth having if its sub-systems really do differ in size; otherwise
		// the assertion above would hold however the code was sized.
		let main_msg_len = verifier
			.iop_verifier()
			.main()
			.oracle_schedule(false)
			.specs()[0]
			.log_msg_len();
		let chip_msg_len = verifier.iop_verifier().chips()[0]
			.oracle_schedule(false)
			.specs()[0]
			.log_msg_len();
		assert_ne!(main_msg_len, chip_msg_len);
	}

	#[test]
	fn setup_rejects_an_invalid_system() {
		let mut cs = composite_system(4);

		// Mutation: drop the chip main calls, leaving every call naming a chip that is not there.
		cs.chips.clear();

		assert!(Verifier::<StdHashSuite>::setup(&cs, 1).is_err());
	}
}

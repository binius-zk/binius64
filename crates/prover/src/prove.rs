// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

//! Proving a whole [`ConstraintSystemM4`](binius_core::constraint_system::m4::ConstraintSystemM4):
//! the main chip and every numbered chip.

use std::{iter, marker::PhantomData};

use binius_alloc::{Allocator, BufferPool};
use binius_compute_fast::FastCompute;
use binius_core::{
	Word,
	constraint_system::{InoutSegment, m4::WitnessM4},
};
use binius_field::PackedField;
use binius_hash_prover::ParallelHashSuite;
use binius_iop_prover::{basefold::compiler::BaseFoldProverCompiler, channel::IOPProverChannel};
use binius_ip_prover::channel::WordIPProverChannel;
use binius_math::ntt::{NeighborsLastMultiThread, domain_context::GaoMateerPreExpanded};
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};
use binius_utils::SerializeBytes;
use binius_verifier::{IOPVerifier, Verifier, config::B128};
use digest::Output;

use crate::{
	Error, MainIOPProver,
	chip::{ChipIOPProver, ProverNtt},
	protocols::shift::KeyCollection,
};

/// Warns once per process if the CPU supports carryless multiply but this build does not use it.
///
/// The GHASH field arithmetic is selected at compile time, so a default-target x86_64 build runs
/// the software multiply even on CPUs with PCLMULQDQ, silently costing an order of magnitude in
/// prover throughput (see issue #1800). Building with `-C target-cpu=native` or
/// `-C target-feature=+pclmulqdq` selects the hardware path.
#[cfg(target_arch = "x86_64")]
fn warn_on_software_field_arithmetic() {
	use std::{arch::is_x86_feature_detected, sync::Once};

	static ONCE: Once = Once::new();
	ONCE.call_once(|| {
		if !cfg!(target_feature = "pclmulqdq") && is_x86_feature_detected!("pclmulqdq") {
			tracing::warn!(
				"this CPU supports carryless multiply (PCLMULQDQ), but the build does not \
				 enable it, so field arithmetic will run in software; rebuild with \
				 `-C target-cpu=native` or `-C target-feature=+pclmulqdq`"
			);
		}
	});
}

#[cfg(not(target_arch = "x86_64"))]
const fn warn_on_software_field_arithmetic() {}

/// IOP prover for a composite system.
///
/// It mirrors [`IOPVerifier`] sub-system for sub-system: [`MainIOPProver`] for the main chip,
/// which runs once, and the data-parallel [`ChipIOPProver`] for each numbered chip's batch of
/// instances. The sub-proofs share one channel, and so one Fiat-Shamir transcript and one combined
/// FRI opening.
///
/// ## What a composite proof does not prove
///
/// Chip calls are unconstrained; see [`IOPVerifier`] for what that leaves out.
pub struct IOPProver {
	/// The prover for the main chip, which runs once.
	main: MainIOPProver,
	/// The prover for each numbered chip's batch of instances, indexed by chip ID.
	chips: Vec<ChipIOPProver>,
}

/// Derives the shift key collections for every sub-system of an [`IOPVerifier`]: main's first
/// over [`InoutSegment::Public`], then each chip's in ID order over [`InoutSegment::Hidden`].
///
/// The two segments are not interchangeable: main's inout values are the statement, whereas each
/// chip's inout values are committed with its private ones.
pub fn build_key_collections(iop_verifier: &IOPVerifier) -> Vec<KeyCollection> {
	iter::once(KeyCollection::build(iop_verifier.main().constraint_system(), InoutSegment::Public))
		.chain(
			iop_verifier
				.chips()
				.iter()
				.map(|chip| KeyCollection::build(chip.constraint_system(), InoutSegment::Hidden)),
		)
		.collect()
}

impl IOPProver {
	/// Builds the sub-provers matching an IOP verifier, deriving each one's shift keys.
	///
	/// The main chip's keys are built over the public segment, since its inout values are the
	/// statement; every chip's are built over the hidden segment, since its inout values are
	/// committed with the private ones. The two are not interchangeable.
	pub fn new(iop_verifier: &IOPVerifier) -> Self {
		let key_collections = build_key_collections(iop_verifier);
		Self::with_key_collections(iop_verifier, key_collections)
	}

	/// Builds the sub-provers matching an IOP verifier from prebuilt shift keys.
	///
	/// # Preconditions
	///
	/// * `key_collections` contains one entry for the main chip (built over
	///   [`InoutSegment::Public`]) followed by one entry per numbered chip in ID order (each built
	///   over [`InoutSegment::Hidden`])
	/// * `key_collections.len() == 1 + iop_verifier.chips().len()`
	///
	/// # Panics
	///
	/// Panics if `key_collections.len() != 1 + iop_verifier.chips().len()`.
	pub(crate) fn with_key_collections(
		iop_verifier: &IOPVerifier,
		key_collections: Vec<KeyCollection>,
	) -> Self {
		warn_on_software_field_arithmetic();
		assert_eq!(
			key_collections.len(),
			1 + iop_verifier.chips().len(),
			"expected one key collection for main and one per chip"
		);
		let mut keys = key_collections.into_iter();
		let main = MainIOPProver::new(
			iop_verifier.main().clone(),
			keys.next()
				.expect("length checked to be at least one above"),
		);
		let chips = iter::zip(iop_verifier.chips(), keys)
			.map(|(chip, key_collection)| ChipIOPProver::new(chip.clone(), key_collection))
			.collect();
		Self { main, chips }
	}

	/// The prover for the main chip.
	pub const fn main(&self) -> &MainIOPProver {
		&self.main
	}

	/// The provers for the numbered chips, indexed by chip ID.
	pub fn chips(&self) -> &[ChipIOPProver] {
		&self.chips
	}

	/// Proves that a witness satisfies the composite system, using an IOP channel.
	///
	/// The sub-proofs run on one channel in the order
	/// [`IOPVerifier::verify`](binius_verifier::IOPVerifier::verify) reads them — the main chip,
	/// then the chips in ID order. One channel is one Fiat-Shamir transcript, so the two orders
	/// must agree exactly.
	///
	/// The main chip's prover observes its own inout values from the witness, so the statement is
	/// not a separate argument here as it is on the verifier.
	///
	/// ## Preconditions
	/// * the witness holds one table per chip of the system this prover was built for
	///
	/// # Errors
	///
	/// Returns an error if the main chip's witness does not fit its committed shape.
	pub fn prove<P, Channel, A>(
		&self,
		witness: &WitnessM4,
		channel: &mut Channel,
		compute: &FastCompute<P, A>,
	) -> Result<(), Error>
	where
		P: PackedField<Scalar = B128>,
		Channel: IOPProverChannel<P, A> + WordIPProverChannel<B128, Word = Word>,
		A: Allocator,
	{
		// A short witness would leave the trailing chips' oracles unsent while the verifier still
		// reads them, so hold the two to the same length rather than letting `zip` truncate.
		assert_eq!(
			witness.tables.len(),
			self.chips.len(),
			"the witness must hold one table per chip of the system this prover was built for"
		);

		self.main
			.prove::<_, P, _>(&witness.main, channel, compute)?;
		for (prover, table) in iter::zip(&self.chips, &witness.tables) {
			prover.prove_chip::<P, _, _, _>(table, channel, compute);
		}
		Ok(())
	}
}

/// Proves a composite system.
///
/// Built from a [`Verifier`], so both sides share one set of FRI parameters.
///
/// See [`IOPVerifier`] for what a composite proof does and does not establish.
pub struct Prover<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
{
	iop_prover: IOPProver,
	/// The precomputed BaseFold prover, holding the NTT and the FRI parameters.
	basefold_compiler: BaseFoldProverCompiler<P, ProverNtt>,
	/// The pool that recycles this prover's working buffers. It lives for the prover's lifetime,
	/// so blocks freed by one proof are reused by the next.
	pool: BufferPool,
	/// The prover creates its Merkle transcript channels with the hash suite `H`, matching the
	/// verifier it was built from.
	_hash_marker: PhantomData<H>,
}

impl<P, H> Prover<P, H>
where
	P: PackedField<Scalar = B128>,
	H: ParallelHashSuite,
	Output<H::LeafHash>: SerializeBytes,
{
	/// Builds the prover from a verifier, inheriting its sub-systems and FRI parameters.
	///
	/// The prover encodes the codeword with the multithreaded NTT, spread across the cores.
	/// Reusing the verifier's compiler keeps both sides on one set of FRI parameters.
	pub fn setup(verifier: &Verifier<H>) -> Self {
		let key_collections = build_key_collections(verifier.iop_verifier());
		Self::setup_with_key_collections(verifier, key_collections)
	}

	/// Builds the prover from a verifier and prebuilt shift key collections, skipping key
	/// construction.
	///
	/// The prover encodes the codeword with the multithreaded NTT, spread across the cores.
	/// Reusing the verifier's compiler keeps both sides on one set of FRI parameters.
	///
	/// # Preconditions
	///
	/// * `key_collections` contains one entry for the main chip (built over
	///   [`InoutSegment::Public`]) followed by one entry per numbered chip in ID order (each built
	///   over [`InoutSegment::Hidden`]), as produced by [`build_key_collections`]
	/// * `key_collections.len() == 1 + verifier.iop_verifier().chips().len()`
	///
	/// # Panics
	///
	/// Panics if `key_collections.len() != 1 + verifier.iop_verifier().chips().len()`.
	pub fn setup_with_key_collections(
		verifier: &Verifier<H>,
		key_collections: Vec<KeyCollection>,
	) -> Self {
		// Reuse the verifier's evaluation domain so both sides agree on the code: its compiler
		// fixed that domain as the Gao-Mateer basis of this dimension.
		let domain_context =
			GaoMateerPreExpanded::generate(verifier.iop_compiler().max_log_domain_size());

		// Spread the NTT across the available cores.
		let log_num_shares = binius_utils::rayon::current_num_threads().ilog2() as usize;
		let ntt = NeighborsLastMultiThread::new(domain_context, log_num_shares);

		// Inherit the verifier's oracle specs and FRI parameters verbatim.
		let basefold_compiler =
			BaseFoldProverCompiler::from_verifier_compiler(verifier.iop_compiler(), ntt);

		Self {
			iop_prover: IOPProver::with_key_collections(verifier.iop_verifier(), key_collections),
			basefold_compiler,
			pool: BufferPool::new(),
			_hash_marker: PhantomData,
		}
	}

	/// Returns a reference to the IOP prover.
	pub const fn iop_prover(&self) -> &IOPProver {
		&self.iop_prover
	}

	/// Proves that a witness satisfies the composite system.
	///
	/// Creates the IOP channel from the transcript, delegates to [`IOPProver::prove`], then
	/// finishes the channel with the combined FRI opening.
	///
	/// # Errors
	///
	/// Returns an error if the main chip's witness does not fit its committed shape.
	pub fn prove<Challenger_>(
		&self,
		witness: &WitnessM4,
		transcript: &mut ProverTranscript<Challenger_>,
	) -> Result<(), Error>
	where
		Challenger_: Challenger,
	{
		let main_cs = self.iop_prover.main().constraint_system();
		// Span attributes report the main chip's counts.
		let _prove_guard = tracing::info_span!(
			"Prove",
			n_hidden_words = main_cs.n_hidden_words(InoutSegment::Public),
			n_bitand = main_cs.and_constraints.len(),
			n_intmul = main_cs.imul_constraints.len(),
		)
		.entered();

		// Working buffers for this proof are drawn from the prover's pool, recycling blocks freed
		// by earlier proofs. The channel commits its Merkle trees out of the same pool.
		let compute = FastCompute::<P, _>::with_allocator(&self.pool);
		// A composite proof is transparent: every oracle is committed without a mask, so the
		// channel draws no randomness.
		let mut channel = self
			.basefold_compiler
			.create_channel_without_zk_from_transcript::<H, Challenger_, _, _>(
				transcript,
				compute.alloc(),
			);
		self.iop_prover
			.prove::<P, _, _>(witness, &mut channel, &compute)?;

		let _scope = tracing::debug_span!("PCS opening").entered();
		channel.finish();

		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use binius_core::{
		ValueTable, constraint_system::m4::ConstraintSystemM4, error::VerificationM4Error,
	};
	use binius_field::PackedGhash1x128b;
	use binius_hash::StdHashSuite;
	use binius_transcript::VerifierTranscript;
	use binius_verifier::config::StdChallenger;

	use super::*;
	use crate::test_utils::{Crc64ChipCircuit, crc64_chip_circuit, crc64_iso_reference};

	type P = PackedGhash1x128b;

	/// The rate every test proves at.
	const LOG_INV_RATE: usize = 1;

	/// The message the fixture absorbs, one chip call per word.
	const MESSAGE: [u64; 4] = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0, u64::MAX];

	/// A message the fixture never absorbs.
	///
	/// Every word differs from the absorbed one, so no instance of an honest run holds any of them.
	const OTHER_MESSAGE: [u64; 4] = [0xdead_beef_dead_beef, 0xcafe_babe_cafe_babe, 1, 0];

	/// Builds the composite fixture and an honest witness over the message it absorbs.
	fn fixture() -> (Crc64ChipCircuit, ConstraintSystemM4, WitnessM4) {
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

		// The witness computes the right thing and satisfies the system, so a proof of it failing
		// to verify below is the protocol's fault and not the fixture's.
		let output = c.circuit.main.circuit.witness_index(c.output);
		assert_eq!(witness.main[output], Word(crc64_iso_reference(&MESSAGE)));
		witness.verify(&cs).unwrap();

		(c, cs, witness)
	}

	/// Proves `witness` against `cs` and returns the proof bytes.
	fn prove(cs: &ConstraintSystemM4, witness: &WitnessM4) -> Vec<u8> {
		let verifier = Verifier::setup(cs, LOG_INV_RATE).unwrap();
		let prover = Prover::<P, StdHashSuite>::setup(&verifier);

		let mut transcript = ProverTranscript::new(StdChallenger::default());
		prover.prove(witness, &mut transcript).unwrap();
		transcript.finalize()
	}

	/// Proves `witness` and checks that the argument accepts the statement it carries.
	fn assert_the_argument_accepts(cs: &ConstraintSystemM4, witness: &WitnessM4) {
		let proof = prove(cs, witness);
		let verifier = Verifier::<StdHashSuite>::setup(cs, LOG_INV_RATE).unwrap();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);

		// Chip calls being unconstrained is what makes accepting a false statement possible.
		// An error here means they have become constrained, so a test built on this pins nothing
		// any more and should assert rejection instead.
		verifier
			.verify(witness.main.inout(), &mut transcript)
			.expect("chip calls are unconstrained, so a statement no instance attests to verifies");
		transcript.finalize().expect("no trailing proof data");
	}

	#[test]
	fn a_composite_proof_verifies() {
		let (_, cs, witness) = fixture();
		let proof = prove(&cs, &witness);

		let verifier = Verifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		verifier
			.verify(witness.main.inout(), &mut transcript)
			.expect("a faithful composite proof verifies");
		transcript.finalize().expect("no trailing proof data");
	}

	#[test]
	fn setup_with_serialized_key_collections_proves_and_verifies() {
		use binius_utils::DeserializeBytes;

		let (_, cs, witness) = fixture();
		let verifier = Verifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();

		let key_collections = build_key_collections(verifier.iop_verifier());
		assert_eq!(key_collections.len(), 1 + cs.chips.len());

		let mut buf = Vec::new();
		key_collections.serialize(&mut buf).unwrap();
		let deserialized_keys = Vec::<KeyCollection>::deserialize(buf.as_slice()).unwrap();

		let prover =
			Prover::<P, StdHashSuite>::setup_with_key_collections(&verifier, deserialized_keys);
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		prover.prove(&witness, &mut prover_transcript).unwrap();

		let mut verifier_transcript = prover_transcript.into_verifier();
		verifier
			.verify(witness.main.inout(), &mut verifier_transcript)
			.expect("proof built from deserialized key collections verifies");
		verifier_transcript.finalize().unwrap();
	}

	#[test]
	fn the_prover_mirrors_the_verifier_sub_system_for_sub_system() {
		let (_, cs, _) = fixture();
		let verifier = Verifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let prover = Prover::<P, StdHashSuite>::setup(&verifier);

		assert_eq!(prover.iop_prover().chips().len(), cs.chips.len());
	}

	#[test]
	fn a_proof_is_rejected_against_another_statement() {
		let (_, cs, witness) = fixture();
		let proof = prove(&cs, &witness);

		// Mutation: one inout word of the statement differs from the one proved.
		let mut inout = witness.main.inout().to_vec();
		inout[0] = Word(inout[0].as_u64() ^ 1);

		let verifier = Verifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		assert!(
			verifier.verify(&inout, &mut transcript).is_err(),
			"a proof of one statement must not verify against another"
		);
	}

	#[test]
	fn a_chip_instance_that_breaks_its_constraints_is_rejected() {
		let (_, cs, mut witness) = fixture();

		// Mutation: flip a bit of the chip's committed table, so one instance no longer satisfies
		// the chip's constraints. Nothing about main changes, so only the chip's sub-proof can
		// catch this — which is the point of the test.
		let table = &witness.tables[0];
		let mut words = table.as_words().to_vec();
		words[0] = Word(words[0].as_u64() ^ 1);
		witness.tables[0] =
			ValueTable::from_hidden_words(table.layout().clone(), table.log_instances(), words);

		let proof = prove(&cs, &witness);

		let verifier = Verifier::<StdHashSuite>::setup(&cs, LOG_INV_RATE).unwrap();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		assert!(
			verifier
				.verify(witness.main.inout(), &mut transcript)
				.is_err(),
			"a chip instance that breaks the chip's constraints must not verify"
		);
	}

	#[test]
	fn a_composite_proof_does_not_bind_the_message_a_statement_names() {
		// A composite proof establishes two things: main's constraints hold, and every committed
		// instance satisfies the chip it belongs to.
		// It does not establish that an instance is the one a call asked for.
		//
		// This fixture makes the difference visible, because main constrains almost nothing:
		//
		//     main       : 1 linear constraint, 0 AND constraints, 4 chip calls
		//     constraint : last state ^ final XOR constant ^ digest = 0
		//     call i     : (state before word i, word i, state after word i)
		//
		// Main takes every state from a hint rather than computing it, so the message words reach
		// the CRC through the calls alone and appear in no constraint at all.
		let (c, cs, mut forged) = fixture();
		let slot = |wire| c.circuit.main.circuit.witness_index(wire);

		// Mutation: overwrite the message words, leaving every state and every instance alone.
		//
		//     statement   : the words of one message, the digest of another
		//     instance #0 : holds the word that was absorbed
		//     call #0     : passes the word that replaced it
		for (&wire, &word) in iter::zip(&c.input, &OTHER_MESSAGE) {
			forged.main[slot(wire)] = Word(word);
		}

		// The digest still belongs to the absorbed message, so the statement is now false.
		assert_ne!(
			forged.main[slot(c.output)],
			Word(crc64_iso_reference(&OTHER_MESSAGE)),
			"the restated statement must be false, or this test pins nothing"
		);

		// Walking call to instance catches it on the first word the two disagree on, which is the
		// callee's second inout value: the message word it absorbs.
		let err = forged.verify(&cs).unwrap_err();
		assert!(
			matches!(
				err,
				VerificationM4Error::CallMismatch {
					chip_id: 0,
					row: 0,
					caller: None,
					call_index: 0,
					word: 1,
					passed,
					served,
				} if passed == OTHER_MESSAGE[0] && served == MESSAGE[0]
			),
			"{err}"
		);

		assert_the_argument_accepts(&cs, &forged);
	}

	#[test]
	fn a_composite_proof_does_not_bind_the_digest_a_statement_claims() {
		// The register states are as free as the message words: main takes them from hints too, and
		// the only constraint holding any of them is the output XOR on the last one.
		//
		//     last state ^ final XOR constant ^ digest = 0
		//
		// That is linear in both words, so shifting the two by one delta keeps it satisfied.
		// The digest is therefore free to be anything at all, not merely another run's.
		let (c, cs, mut forged) = fixture();
		let slot = |wire| c.circuit.main.circuit.witness_index(wire);

		// Mutation: shift the last state and the digest by the same delta.
		// Every instance is left alone, so the only call that stops matching is the last one.
		const DELTA: u64 = 0xdead_beef_dead_beef;
		let honest_state = forged.main[slot(c.last_state)].as_u64();
		let honest_digest = forged.main[slot(c.output)].as_u64();
		forged.main[slot(c.last_state)] = Word(honest_state ^ DELTA);
		forged.main[slot(c.output)] = Word(honest_digest ^ DELTA);

		// The claimed digest is no longer the one the absorbed message hashes to.
		assert_ne!(
			forged.main[slot(c.output)],
			Word(crc64_iso_reference(&MESSAGE)),
			"the claimed digest must be false, or this test pins nothing"
		);

		// The last of the four calls is where it shows: its third inout value is the state the call
		// asks for, and the instance serving it still holds the honest one.
		let err = forged.verify(&cs).unwrap_err();
		assert!(
			matches!(
				err,
				VerificationM4Error::CallMismatch {
					chip_id: 0,
					row: 3,
					caller: None,
					call_index: 3,
					word: 2,
					passed,
					served,
				} if passed == honest_state ^ DELTA && served == honest_state
			),
			"{err}"
		);

		assert_the_argument_accepts(&cs, &forged);
	}
}

// Copyright 2026 The Binius Developers

//! The circuit that verifies a Binius64 proof, built once per inner shape.
//!
//! ```text
//!   inner shape      ->  build    ->  circuit
//!   circuit + proof  ->  witness  ->  values that satisfy it
//! ```
//!
//! A shape is everything the protocol fixes before any proof exists: the constraint system, the
//! FRI parameters, the oracle specs. No length in the protocol depends on a received value, so
//! one circuit verifies every proof of that shape.
//!
//! [`RecursiveCircuit::build`] therefore reads a [`VerifierM4`] and never a proof.
//! A proof is needed only to fill a witness.
//!
//! # Going deeper
//!
//! What `build` returns is an ordinary circuit, so it has an ordinary [`VerifierM4`].
//! Building again over that verifier is one level deeper.
//!
//! ```text
//!   VerifierM4(inner) -> build -> circuit_1 -> VerifierM4(circuit_1) -> build -> circuit_2
//! ```
//!
//! What a level costs depends on how it settles the inner wiring claims.
//!
//! Evaluating the claims as constraints walks every inner constraint.
//! A level then costs about fifteen times the level below, and the tower diverges.
//!
//! Putting the claims on public wires instead leaves them unchecked.
//! Each claim is logarithmic in its sub-system, so the cost proportional to the inner system
//! disappears.
//! A level then costs under six times the level below.
//!
//! Deferring moves work rather than removing it.
//! Whoever holds the outer proof owes the checks.
//! Nothing anywhere verifies the claims unless those checks run.

use std::iter;

use binius_core::{constraint_system::ValueVec, word::Word};
use binius_field::Ghash128b as B128;
use binius_frontend::{Circuit, PopulateError, Wire, WitnessFiller};
use binius_hash::StdHashSuite;
use binius_ip::channel::WordIPVerifierChannel;
use binius_transcript::VerifierTranscript;
use binius_verifier::{
	VerifierM4,
	config::StdChallenger,
	protocols::shift::{DeferredWiringClaim, WiringEvalClaim},
};

use crate::{Binius64BuilderChannel, Recorded, WitnessFillerChannel, merkle::element_words};

/// Why a recursive circuit could not be built, or its witness could not be filled.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	/// The statement handed to [`RecursiveCircuit::witness`] is the wrong length.
	#[error("the inner statement holds {expected} words, and {actual} were supplied")]
	StatementLength {
		/// The inner constraint system's inout count.
		expected: usize,
		/// What the caller supplied.
		actual: usize,
	},

	/// Running the verifier over a recursion channel failed.
	#[error("verifier error: {0}")]
	Verifier(#[from] binius_verifier::Error),

	/// The oracle layer rejected the run.
	#[error("IOP channel error: {0}")]
	IOPChannel(#[from] binius_iop::channel::Error),

	/// The replayed values leave the recorded circuit unsatisfied.
	#[error("the recorded circuit is not satisfied by the replayed witness")]
	Unsatisfied(PopulateError),

	/// Wiring claims were asked for from a circuit that checks them in-circuit.
	#[error("this circuit discharges the wiring claims in-circuit, so nothing is left to check")]
	NothingDeferred,
}

/// What a recursive circuit does with the inner proof's wiring claims.
///
/// Each sub-system raises one claim saying its wiring multilinear evaluates to a stated value.
/// Discharging them means evaluating each multilinear, which reads every operand term of the inner
/// system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Discharge {
	/// Evaluate the claims as constraints, inside the circuit.
	///
	/// Self-contained: an outer proof needs nothing checked beside it.
	/// The cost tracks the inner system, so a tower of these cannot close.
	#[default]
	InCircuit,

	/// Put the claims on public wires and leave them unchecked.
	///
	/// Each claim is logarithmic in its sub-system, so this is the cheap half of the trade.
	/// It is only sound if someone settles the claims afterwards.
	Deferred,
}

/// A Binius64 circuit that verifies composite M4 Binius64 proofs of one inner shape.
///
/// The inner statement is the circuit's public interface. Whoever checks an outer proof reads
/// which statement was verified, rather than trusting whoever filled the witness.
///
/// The shape is owned rather than borrowed, so a witness cannot be filled against a verifier
/// that differs from the one the circuit was recorded from.
///
/// See [`IOPVerifierM4`](binius_verifier::IOPVerifierM4) for what a composite proof does and does
/// not establish.
pub struct RecursiveCircuit {
	/// The inner shape this circuit verifies.
	///
	/// Held because filling a witness replays the same verifier that built the circuit.
	/// A different one would visit different operations and desync the wire cursor.
	verifier: VerifierM4<StdHashSuite>,

	/// The compiled circuit, and the wires a witness must supply.
	recorded: Recorded,

	/// One public wire per inner statement word.
	///
	/// Each is constrained to equal the word the verifier read, so the two cannot disagree.
	statement: Vec<Wire>,

	/// The wiring claims this circuit exported, when it exported them.
	///
	/// Absent when the circuit checked the claims as constraints instead.
	deferred: Option<Deferred>,
}

/// The wiring claims a recursive circuit exported rather than checked.
struct Deferred {
	/// The inout wires carrying every exported claim in sub-system order (main first, then
	/// chips by ID): two per element, low half then high half. Within each claim, inputs come
	/// first and the claimed evaluation is last.
	///
	/// Invariant: `wires.len() == 2 * claim_n_elems.iter().sum::<usize>()`.
	wires: Vec<Wire>,
	/// Number of field elements (`inputs.len() + 1`) in each exported claim, in sub-system
	/// order.
	claim_n_elems: Vec<usize>,
}

impl RecursiveCircuit {
	/// Records `verifier`'s run as a circuit that verifies any proof of its shape.
	///
	/// The whole inner statement is bound to public inputs. A caller wanting to expose only part
	/// of it drives [`Binius64BuilderChannel`] directly and chooses what to
	/// [`bind_public`](Binius64BuilderChannel::bind_public).
	///
	/// [`VerifierM4`] is [`Clone`], so a caller still needing the shape elsewhere clones it here
	/// rather than paying for a clone this constructor does not need.
	///
	/// # Errors
	///
	/// Returns [`Error::Verifier`] when the shape itself is unsatisfiable, which a build-time
	/// constant assertion decides before any proof exists.
	pub fn build(verifier: VerifierM4<StdHashSuite>) -> Result<Self, Error> {
		Self::build_with(verifier, Discharge::InCircuit)
	}

	/// Records the verifier's run, settling the inner wiring claims the way the caller asks.
	///
	/// The two settlements differ in cost and in what they oblige.
	///
	/// # Errors
	///
	/// Returns an error when the shape itself is unsatisfiable.
	pub fn build_with(
		verifier: VerifierM4<StdHashSuite>,
		discharge: Discharge,
	) -> Result<Self, Error> {
		let mut channel = verifier
			.iop_compiler()
			.create_channel(Binius64BuilderChannel::new());

		// Invariant: on this channel `observe_words` reads the length and never the values.
		//
		// It allocates one witness wire per word and absorbs those wires, so the statement
		// enters as circuit input rather than as a constant. That is what keeps one circuit good
		// for every proof of this shape, and it is why a placeholder is sound here.
		let n_inout = verifier.iop_verifier().main().constraint_system().n_inout;
		let statement = channel.observe_words(&vec![Word::ZERO; n_inout]);

		// The verifier's own arithmetic becomes constraints, down to every assertion along the way.
		let claims = verifier.iop_verifier().verify(&statement, &mut channel)?;

		// Invariant: the wiring claims are the only cost that tracks the inner system's size.
		//
		// So they are the only part of the replay worth a choice.
		let exported = match discharge {
			Discharge::InCircuit => {
				for claim in claims {
					claim
						.check_symbolic(&mut channel)
						.map_err(binius_verifier::Error::from)?;
				}
				None
			}
			Discharge::Deferred => Some(
				claims
					.into_iter()
					.map(WiringEvalClaim::defer)
					.collect::<Vec<_>>(),
			),
		};

		let mut builder_channel = channel.finish()?;

		// The inner statement is bound first, followed by each sub-system's claim (main first,
		// then chips by ID).
		//
		//     outer statement:  [ inner statement | claim 0 | claim 1 | ... ]
		//
		// Settling the claims later reads that layout back.
		let statement = builder_channel.bind_public(statement);
		let deferred = exported.map(|claims| {
			let claim_n_elems = claims
				.iter()
				.map(|claim| claim.inputs.len() + 1)
				.collect::<Vec<_>>();
			let elems = claims
				.into_iter()
				.flat_map(|DeferredWiringClaim { inputs, claimed }| {
					inputs.into_iter().chain(iter::once(claimed))
				})
				.collect::<Vec<_>>();
			Deferred {
				wires: builder_channel.bind_public_elems(&elems),
				claim_n_elems,
			}
		});

		Ok(Self {
			verifier,
			recorded: builder_channel.build(),
			statement,
			deferred,
		})
	}

	/// The compiled circuit.
	pub const fn circuit(&self) -> &Circuit {
		&self.recorded.circuit
	}

	/// The inner shape this circuit verifies.
	pub const fn inner(&self) -> &VerifierM4<StdHashSuite> {
		&self.verifier
	}

	/// The public wires carrying the inner statement, in inout order.
	pub fn statement(&self) -> &[Wire] {
		&self.statement
	}

	/// The inout wires carrying the exported wiring claims, in sub-system order (main first, then
	/// chips by ID).
	///
	/// Absent when the circuit checked the claims as constraints instead.
	///
	/// Two wires per element, low half then high half.
	/// Within each claim, inputs come first and the claimed evaluation is last (not last in the
	/// slice as a whole when chips are present).
	pub fn deferred_wires(&self) -> Option<&[Wire]> {
		self.deferred.as_ref().map(|d| d.wires.as_slice())
	}

	/// Settles the wiring claims this circuit exported, reading them off the outer statement.
	///
	/// This is the check a deferred circuit skipped.
	/// **Without it the outer proof attests to less than a verification.**
	/// The inner proof's wiring constraints are then checked nowhere, by nobody.
	///
	/// The argument is the outer proof's public values.
	/// The inner statement occupies its front, and the exported claims follow in sub-system order
	/// (main first, then chips by ID).
	///
	/// The cost is one native evaluation of each sub-system's wiring multilinear.
	/// That is ordinary work outside a circuit.
	/// It is paid once, however many levels deferred into it.
	///
	/// # Errors
	///
	/// Returns an error when the circuit checked the claims in-circuit.
	///
	/// Returns an error when the values are not this circuit's statement.
	///
	/// Returns an error when any claim does not hold.
	pub fn check_deferred(&self, outer_inout: &[Word]) -> Result<(), Error> {
		let Some(deferred) = &self.deferred else {
			return Err(Error::NothingDeferred);
		};

		// The claims sit behind the inner statement, so the two lengths together fix the layout.
		//
		// A mismatch means the caller handed over some other circuit's statement.
		let expected = self.statement.len() + deferred.wires.len();
		if outer_inout.len() != expected {
			return Err(Error::StatementLength {
				expected,
				actual: outer_inout.len(),
			});
		}

		assert_eq!(
			deferred.claim_n_elems.len(),
			1 + self.verifier.iop_verifier().chips().len(),
			"deferred claims must match main plus every chip"
		);

		// Each element is the low-half, high-half pair the binding placed.
		//
		// Claims arrive in sub-system order (main first, then chips by ID); within each claim,
		// inputs come first and the claimed evaluation is last.
		let (pairs, _) = outer_inout[self.statement.len()..].as_chunks::<2>();
		let elems = pairs
			.iter()
			.map(|pair| {
				B128::new((u128::from(pair[1].as_u64()) << 64) | u128::from(pair[0].as_u64()))
			})
			.collect::<Vec<_>>();

		let wirings = iter::once(self.verifier.iop_verifier().main().wiring()).chain(
			self.verifier
				.iop_verifier()
				.chips()
				.iter()
				.map(|chip| chip.wiring()),
		);

		let mut rest = elems.as_slice();
		for (wiring, &n_elems) in iter::zip(wirings, &deferred.claim_n_elems) {
			let (chunk, tail) = rest.split_at(n_elems);
			rest = tail;
			let (&claimed, inputs) = chunk
				.split_last()
				.expect("a bound claim holds at least its claimed evaluation");
			let claim = DeferredWiringClaim {
				inputs: inputs.to_vec(),
				claimed,
			};
			claim.check(wiring).map_err(binius_verifier::Error::from)?;
		}
		assert!(rest.is_empty(), "exported claim lengths must partition the deferred elements");

		Ok(())
	}

	/// Verifies an outer proof of this circuit, settling everything it defers.
	///
	/// This is the safe way to check an outer proof.
	/// It exists because the unsafe way is otherwise shorter.
	///
	/// Deferred claims make the proof alone attest to less than a verification.
	/// Nothing about the proof says so.
	///
	/// ```text
	///   the outer proof verifies  +  the deferred claims hold  =  the inner proof verifies
	/// ```
	///
	/// See [`IOPVerifierM4`](binius_verifier::IOPVerifierM4) for what a composite proof does and
	/// does not establish.
	///
	/// The verifier passed in must be one for this circuit.
	/// A different system would check a different proof.
	///
	/// # Errors
	///
	/// Returns an error when the outer proof does not verify.
	///
	/// Returns an error when any deferred claim does not hold.
	pub fn verify_outer(
		&self,
		outer: &VerifierM4<StdHashSuite>,
		inout: &[Word],
		proof: Vec<u8>,
	) -> Result<(), Error> {
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		outer.verify(inout, &mut transcript)?;
		transcript
			.finalize()
			.map_err(binius_verifier::Error::from)?;

		// An in-circuit discharge already checked the claims as constraints.
		//
		// So there is nothing left to settle, and nothing to complain about.
		if self.deferred.is_some() {
			self.check_deferred(inout)?;
		}
		Ok(())
	}

	/// The compiled circuit, and the inventory of wires a witness supplies.
	///
	/// The inventory names the operation that allocated each wire, so it reads as a breakdown of
	/// what the proof had to carry.
	pub const fn recorded(&self) -> &Recorded {
		&self.recorded
	}

	/// Fills the witness that satisfies this circuit for one inner proof.
	///
	/// `inout` lands twice: on the public wires an outer proof exposes, and on the wires the
	/// replay fills. The binding [`build`](Self::build) emitted constrains the two equal, so a
	/// caller cannot claim one statement while verifying a proof of another.
	///
	/// # Errors
	///
	/// Returns [`Error::StatementLength`] when `inout` is not the inner statement's length.
	///
	/// Returns [`Error::Verifier`] when the transcript does not carry a well-formed proof.
	///
	/// Returns [`Error::Unsatisfied`] when the replayed values leave the circuit unsatisfied,
	/// which is where tampered proof data lands.
	pub fn witness(&self, inout: &[Word], proof: Vec<u8>) -> Result<ValueVec, Error> {
		let mut filler = self.fill(inout, proof)?;

		self.recorded
			.circuit
			.populate_wire_witness(&mut filler)
			.map_err(Error::Unsatisfied)?;

		Ok(filler.into_value_vec())
	}

	/// Replays the proof into a filler, and hands it back before the circuit checks it.
	///
	/// Ordinary use wants [`witness`](Self::witness), which checks. This is the seam for a caller
	/// that must read or perturb what the replay wrote first — a test pinning which constraint
	/// rejects a tampered proof, say.
	///
	/// What comes back is filled, not checked. A caller owes it
	/// [`populate_wire_witness`](Circuit::populate_wire_witness) before the values mean anything:
	/// that call is what derives every internal wire and decides whether the circuit holds.
	///
	/// # Errors
	///
	/// As [`witness`](Self::witness), minus [`Error::Unsatisfied`], which only the check reaches.
	pub fn fill(&self, inout: &[Word], proof: Vec<u8>) -> Result<WitnessFiller<'_>, Error> {
		if inout.len() != self.statement.len() {
			return Err(Error::StatementLength {
				expected: self.statement.len(),
				actual: inout.len(),
			});
		}

		let mut filler = self.recorded.circuit.new_witness_filler();

		// The public half of every binding is supplied by whoever checks the outer proof.
		for (&wire, &word) in iter::zip(&self.statement, inout) {
			filler[wire] = word;
		}

		self.replay(inout, proof, &mut filler)?;

		Ok(filler)
	}

	/// Runs the verifier over the real transcript, writing what it reads into the recorded wires.
	///
	/// The build and this replay reach the same operations in the same order, so one cursor pairs
	/// what the replay saw with the wire the build allocated for it.
	fn replay(
		&self,
		inout: &[Word],
		proof: Vec<u8>,
		filler: &mut WitnessFiller<'_>,
	) -> Result<(), Error> {
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		let filler_channel = WitnessFillerChannel::<_, StdChallenger, StdHashSuite>::new(
			&mut transcript,
			filler,
			self.recorded.inputs.clone(),
		);

		let mut channel = self.verifier.iop_compiler().create_channel(filler_channel);

		let statement = channel.observe_words(inout);
		let claims = self
			.verifier
			.iop_verifier()
			.verify(&statement, &mut channel)?;

		// This channel carries values, so the same claims come back concrete here.
		//
		// Those values are what the bound public wires need.
		// The build's equality then pins them against the wires the circuit derived.
		//
		// Asserting is a no-op on this channel, so mirroring the in-circuit checks costs nothing.
		let exported = match self.deferred {
			None => {
				for claim in claims {
					claim
						.check_symbolic(&mut channel)
						.map_err(binius_verifier::Error::from)?;
				}
				None
			}
			Some(_) => Some(
				claims
					.into_iter()
					.map(WiringEvalClaim::defer)
					.collect::<Vec<_>>(),
			),
		};

		// Checks the replay consumed exactly the wires the build recorded, no more and no fewer.
		// This also ends the channel's borrow of the filler, so the claims can be written below.
		channel.finish()?.finish();

		if let (Some(deferred), Some(claims)) = (&self.deferred, exported) {
			let words = claims
				.iter()
				.flat_map(|claim| claim.inputs.iter().chain(iter::once(&claim.claimed)))
				.flat_map(|elem| element_words(u128::from(*elem)))
				.collect::<Vec<_>>();
			assert_eq!(
				words.len(),
				deferred.wires.len(),
				"replayed deferred claims must match the wires bound at build time"
			);
			for (&wire, word) in iter::zip(&deferred.wires, words) {
				filler[wire] = Word(word);
			}
		}

		Ok(())
	}
}

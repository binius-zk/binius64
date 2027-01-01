// Copyright 2026-2027 The Binius Developers

//! Prover for the BitAnd sumcheck batched with the operand-column MLE-checks.
//!
//! See [`binius_verifier::protocols::rerand`] for the protocol.

use std::iter;

use binius_compute::{BoundComposition, Column, Compute};
use binius_core::word::Word;
use binius_field::BinaryField;
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{
		MleToSumCheckDecorator, PaddedSumcheckDecorator, batch::batch_prove_and_write_evals,
		common::MleCheckProver, compute::ComputeMleCheckProver,
	},
};
use binius_math::inner_product::inner_product;
use binius_verifier::protocols::rerand::{OperandClaims, RerandOutput, SUMCHECK_DEGREE};
use either::Either;

/// One reduction's operand word columns with their per-bit claims.
pub struct OperandWitness<'a, F, WordSlice> {
	/// One column per operand, in the same order as `claims.columns`.
	pub words: Vec<WordSlice>,
	/// The per-bit claims on the columns, at the reduction's point.
	pub claims: OperandClaims<'a, F>,
}

/// Proves the BitAnd sumcheck batched with the operand-column MLE-checks.
///
/// Every summand runs as a sumcheck in plain form, zero-padded on its high variables to the
/// longest summand's variable count. The evaluations go out flat in summand order:
/// `[a, b, c, sigma_1, ..., sigma_n]`.
///
/// # Arguments
///
/// * `bitand` - the BitAnd MLE-check prover, from the univariate skip's fold.
/// * `bitand_claim` - its claim, the univariate-skip polynomial at `z`.
/// * `lagrange` - the Lagrange weights at `z` on the 64-point domain.
/// * `operands` - the operand columns of each multiplication reduction, with their claims; each
///   column's word slice must be resident on `compute`.
/// * `channel` - the prover channel for sending round polynomials and evaluations and sampling
///   challenges.
/// * `compute` - the compute backend used to fold the operand word columns and execute their
///   MLE-check provers.
///
/// The per-bit claims of `operands` must be in the transcript before `z` was drawn, matching
/// [`binius_verifier::protocols::rerand::verify`].
///
/// # Preconditions
///
/// * each operand has at least one column (`words` is non-empty)
/// * each operand's column count equals its claim count
/// * each column's length rounds up to `2^point.len()` for its reduction's point
pub fn prove<'a, F, C, Channel>(
	bitand: impl MleCheckProver<F>,
	bitand_claim: F,
	lagrange: &[F; Word::BITS],
	operands: &[OperandWitness<'a, F, C::WordSlice<'a>>],
	channel: &mut Channel,
	compute: &C,
) -> RerandOutput<F>
where
	F: BinaryField,
	C: Compute<F> + 'a,
	Channel: IPProverChannel<F>,
{
	let _scope = tracing::debug_span!("BitAnd batched sumcheck").entered();

	for operand in operands {
		assert!(!operand.words.is_empty(), "each operand reduction must have at least one column");
		assert_eq!(operand.words.len(), operand.claims.columns.len());
	}

	// ponytail: ten columns in the sumcheck where two theta-combined tables would do (spec §4.7.1).
	// Combine them only if this sumcheck shows in a profile.
	let word_slices = operands
		.iter()
		.flat_map(|operand| operand.words.iter().copied())
		.collect::<Vec<_>>();
	let mut folded_cols = compute
		.exec(compute.fold_words_batch(&word_slices, lagrange))
		.into_iter();

	let operand_provers = operands.iter().map(|operand| {
		let OperandClaims { point, columns } = &operand.claims;
		let cols = folded_cols
			.by_ref()
			.take(operand.words.len())
			.map(Column::Owned)
			.collect::<Vec<_>>();
		let claims = columns
			.iter()
			.map(|per_bit_claims| {
				inner_product(per_bit_claims.iter().copied(), lagrange.iter().copied())
			})
			.collect::<Vec<_>>();
		let bound_claims = claims
			.iter()
			.enumerate()
			.map(|(col_idx, &claim)| (claim, BoundComposition::identity(col_idx)))
			.collect::<Vec<_>>();
		(ComputeMleCheckProver::new(compute, cols, bound_claims, point.to_vec()), claims)
	});
	let summands = iter::once((Either::Left(bitand), vec![bitand_claim]))
		.chain(operand_provers.map(|(prover, claims)| (Either::Right(prover), claims)))
		.collect::<Vec<_>>();

	let n_vars = summands
		.iter()
		.map(|(prover, _)| prover.n_vars())
		.max()
		.expect("the BitAnd summand is always present");
	let provers = summands
		.into_iter()
		.map(|(prover, claims)| {
			let n_extra_vars = n_vars - prover.n_vars();
			let prover = MleToSumCheckDecorator::new(prover);
			PaddedSumcheckDecorator::new(prover, n_extra_vars, claims, SUMCHECK_DEGREE)
		})
		.collect();

	let output = batch_prove_and_write_evals(provers, channel);

	let mut evals = output.multilinear_evals.into_iter();
	let bitand_evals = evals
		.next()
		.and_then(|evals| evals.try_into().ok())
		.expect("the BitAnd summand reduces to its three columns");
	let operand_evals = evals.flatten().collect();
	let mut eval_point = output.challenges;
	eval_point.reverse();
	RerandOutput {
		eval_point,
		bitand_evals,
		operand_evals,
	}
}

#[cfg(test)]
mod tests {
	use std::{array, iter::repeat_with};

	use binius_compute::{ReferenceCompute, fake::FakeDeviceCompute};
	use binius_compute_fast::FastCompute;
	use binius_field::{Field, Random, Rijndael8b as B8, arch::OptimalPackedB128};
	use binius_ip::channel::Error as ChannelError;
	use binius_math::{
		BinarySubspace,
		multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate},
		test_utils::random_scalars,
		univariate::EvaluationDomain,
	};
	use binius_transcript::{ProverTranscript, VerifierTranscript};
	use binius_verifier::{
		Error as VerifierError,
		config::{B128, StdChallenger},
		protocols::{bitand::AndCheckOutput, rerand as verifier_rerand},
		reduction::verify_bitand_reduction,
	};
	use rand::prelude::*;

	use super::*;
	use crate::protocols::bitand;

	fn random_words(rng: &mut StdRng, n: usize) -> Vec<Word> {
		repeat_with(|| Word(rng.random())).take(n).collect()
	}

	/// A synthetic multiplication reduction: random word columns, and their honest per-bit claims
	/// at a random point.
	struct Reduction {
		columns: Vec<Vec<Word>>,
		point: Vec<B128>,
		per_bit_claims: Vec<[B128; Word::BITS]>,
	}

	impl Reduction {
		fn random(rng: &mut StdRng, n_vars: usize, n_columns: usize) -> Self {
			let point = random_scalars::<B128>(&mut *rng, n_vars);
			let eq = eq_ind_partial_eval_scalars(&point);
			let columns = repeat_with(|| random_words(rng, 1 << n_vars))
				.take(n_columns)
				.collect::<Vec<_>>();
			// Bit `i` of every word, as a multilinear, evaluated at the point.
			let per_bit_claims = columns
				.iter()
				.map(|words| {
					array::from_fn(|bit| {
						iter::zip(words, &eq)
							.filter(|(word, _)| (word.0 >> bit) & 1 == 1)
							.map(|(_, &eq)| eq)
							.sum()
					})
				})
				.collect();
			Self {
				columns,
				point,
				per_bit_claims,
			}
		}

		fn claims(&self) -> OperandClaims<'_, B128> {
			OperandClaims {
				point: &self.point,
				columns: self.per_bit_claims.iter().collect(),
			}
		}

		fn witness(&self) -> OperandWitness<'_, B128, &[Word]> {
			OperandWitness {
				words: self.columns.iter().map(Vec::as_slice).collect(),
				claims: self.claims(),
			}
		}
	}

	fn andcheck_domain() -> BinarySubspace<B128> {
		BinarySubspace::<B8>::with_dim(Word::LOG_BITS + 1).isomorphic()
	}

	/// Proves BitAnd over random columns of `2^log_and` rows, batched with `reductions`.
	fn prove_random(
		rng: &mut StdRng,
		log_and: usize,
		reductions: &[Reduction],
	) -> (AndCheckOutput<B128>, Vec<u8>) {
		let columns = [
			random_words(rng, 1 << log_and),
			random_words(rng, 1 << log_and),
		];
		let operands = reductions
			.iter()
			.map(Reduction::witness)
			.collect::<Vec<_>>();
		let compute = FastCompute::<OptimalPackedB128>::new();
		let mut transcript = ProverTranscript::new(StdChallenger::default());
		let output = bitand::prove::<_, B128, OptimalPackedB128, _, _>(
			columns,
			&operands,
			&mut transcript,
			&compute,
		);
		(output, transcript.finalize())
	}

	fn verify_proof(
		log_and: usize,
		reductions: &[Reduction],
		proof: Vec<u8>,
	) -> Result<AndCheckOutput<B128>, VerifierError> {
		let claims = reductions.iter().map(Reduction::claims).collect::<Vec<_>>();
		let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof);
		let output =
			verify_bitand_reduction(log_and, &andcheck_domain(), &claims, &mut transcript)?;
		transcript.finalize().expect("no trailing proof data");
		Ok(output)
	}

	#[test]
	fn prover_and_verifier_agree() {
		let mut rng = StdRng::seed_from_u64(0);
		// `(log_and, [log_z per reduction])`: shorter, equal and longer than BitAnd, two reductions
		// of different lengths, no reductions, an empty BitAnd axis, and zero-variable operand
		// reductions.
		let grid: [(usize, &[usize]); 8] = [
			(5, &[3]),
			(4, &[4]),
			(3, &[5]),
			(4, &[2, 6]),
			(4, &[]),
			(0, &[2]),
			(4, &[0]),
			(0, &[0]),
		];
		for (log_and, log_zs) in grid {
			// IntMul's and BinMul's column counts, alternating.
			let reductions = iter::zip(log_zs, [4, 6])
				.map(|(&n_vars, n_columns)| Reduction::random(&mut rng, n_vars, n_columns))
				.collect::<Vec<_>>();
			let (output, proof) = prove_random(&mut rng, log_and, &reductions);
			let verified = verify_proof(log_and, &reductions, proof).unwrap();
			assert_eq!(output, verified, "at log_and = {log_and}, log_zs = {log_zs:?}");

			// Each operand eval is its folded column at its point's prefix of the unified point.
			let lagrange = <[B128; Word::BITS]>::try_from(
				andcheck_domain()
					.reduce_dim(Word::LOG_BITS)
					.lagrange_evals(&output.z_challenge),
			)
			.unwrap();
			let compute = FastCompute::<B128>::new();
			let word_slices = reductions
				.iter()
				.flat_map(|reduction| reduction.columns.iter().map(Vec::as_slice))
				.collect::<Vec<_>>();
			let folded_cols = compute.exec(compute.fold_words_batch(&word_slices, &lagrange));
			let rerand = output.rerand;
			let points = reductions.iter().flat_map(|reduction| {
				iter::repeat_n(&rerand.eval_point[..reduction.point.len()], reduction.columns.len())
			});
			let expected = iter::zip(&folded_cols, points)
				.map(|(folded, point)| evaluate(folded, point))
				.collect::<Vec<_>>();
			assert_eq!(rerand.operand_evals, expected);
		}
	}

	#[test]
	fn mutated_operand_eval_is_rejected() {
		let mut rng = StdRng::seed_from_u64(1);
		let reductions = [Reduction::random(&mut rng, 5, 4)];
		let (_, mut proof) = prove_random(&mut rng, 4, &reductions);

		// The last operand eval is the proof's final element.
		*proof.last_mut().unwrap() ^= 1;

		let err = verify_proof(4, &reductions, proof).unwrap_err();
		assert!(matches!(err, VerifierError::Channel(ChannelError::InvalidAssert)));
	}

	#[test]
	fn mutated_per_bit_claim_is_rejected() {
		let mut rng = StdRng::seed_from_u64(2);
		let mut reductions = [Reduction::random(&mut rng, 3, 6)];
		let (_, proof) = prove_random(&mut rng, 4, &reductions);

		reductions[0].per_bit_claims[2][17] += B128::ONE;

		let err = verify_proof(4, &reductions, proof).unwrap_err();
		assert!(matches!(err, VerifierError::Channel(ChannelError::InvalidAssert)));
	}

	/// Runs `rerand::prove` on `compute` with pre-uploaded operand word columns and a synthetic
	/// BitAnd MLE-check prover backed by `ReferenceCompute`, invoking `after_upload` right before
	/// `rerand::prove` so callers can snapshot backend counters.
	fn run_rerand_on_backend<C: Compute<B128>>(
		compute: &C,
		zerocheck_point: &[B128],
		bitand_cols: &[Vec<B128>; 3],
		bitand_claim: B128,
		lagrange: &[B128; Word::BITS],
		reductions: &[Reduction],
		after_upload: impl FnOnce(),
	) -> (RerandOutput<B128>, Vec<u8>) {
		let uploaded = reductions
			.iter()
			.map(|r| {
				r.columns
					.iter()
					.map(|words| compute.copy_words_from_host(words))
					.collect::<Vec<_>>()
			})
			.collect::<Vec<_>>();
		after_upload();
		let operands = iter::zip(reductions, &uploaded)
			.map(|(r, words)| OperandWitness {
				words: words.iter().map(|w| compute.as_word_slice(w)).collect(),
				claims: r.claims(),
			})
			.collect::<Vec<_>>();
		let bitand = ComputeMleCheckProver::new(
			&ReferenceCompute,
			bitand_cols.iter().cloned().map(Column::Owned).collect(),
			vec![(bitand_claim, BoundComposition::mul_constraint([0, 1, 2]))],
			zerocheck_point.to_vec(),
		);
		let mut transcript = ProverTranscript::new(StdChallenger::default());
		let output = prove(bitand, bitand_claim, lagrange, &operands, &mut transcript, compute);
		(output, transcript.finalize())
	}

	#[test]
	fn prove_backends_agree_and_fake_device_counts() {
		let mut rng = StdRng::seed_from_u64(3);
		let cases: [(usize, &[usize]); 5] =
			[(4, &[2, 6]), (4, &[0, 3]), (4, &[0]), (0, &[0]), (4, &[])];
		for (log_and, log_zs) in cases {
			let zerocheck_point = random_scalars::<B128>(&mut rng, log_and);
			let bitand_cols: [Vec<B128>; 3] =
				array::from_fn(|_| random_scalars::<B128>(&mut rng, 1 << log_and));
			let eq = eq_ind_partial_eval_scalars(&zerocheck_point);
			let bitand_claim: B128 = (0..1 << log_and)
				.map(|i| eq[i] * (bitand_cols[0][i] * bitand_cols[1][i] - bitand_cols[2][i]))
				.sum();
			let z = B128::random(&mut rng);
			let lagrange: [B128; Word::BITS] = andcheck_domain()
				.reduce_dim(Word::LOG_BITS)
				.lagrange_evals(&z)
				.try_into()
				.expect("64-point domain has Word::BITS Lagrange weights");
			let reductions = iter::zip(log_zs, [4, 6])
				.map(|(&n_vars, n_columns)| Reduction::random(&mut rng, n_vars, n_columns))
				.collect::<Vec<_>>();

			let fast = FastCompute::<OptimalPackedB128>::new();
			let fast_res = run_rerand_on_backend(
				&fast,
				&zerocheck_point,
				&bitand_cols,
				bitand_claim,
				&lagrange,
				&reductions,
				|| {},
			);
			let ref_res = run_rerand_on_backend(
				&ReferenceCompute,
				&zerocheck_point,
				&bitand_cols,
				bitand_claim,
				&lagrange,
				&reductions,
				|| {},
			);

			let device = FakeDeviceCompute::<B128>::default();
			let mut before = None;
			let fake_res = run_rerand_on_backend(
				&device,
				&zerocheck_point,
				&bitand_cols,
				bitand_claim,
				&lagrange,
				&reductions,
				|| before = Some(device.stats()),
			);
			let before = before.unwrap();
			let after = device.stats();

			assert_eq!(fast_res, ref_res, "fast vs ref at ({log_and}, {log_zs:?})");
			assert_eq!(fake_res, ref_res, "fake vs ref at ({log_and}, {log_zs:?})");

			// Verify with the real verifier.
			let claims = reductions.iter().map(Reduction::claims).collect::<Vec<_>>();
			let mut verifier_transcript =
				VerifierTranscript::new(StdChallenger::default(), ref_res.1);
			let verified = verifier_rerand::verify(
				&zerocheck_point,
				bitand_claim,
				&lagrange,
				&claims,
				&mut verifier_transcript,
			)
			.unwrap();
			verifier_transcript
				.finalize()
				.expect("no trailing proof data");
			assert_eq!(ref_res.0, verified, "verifier at ({log_and}, {log_zs:?})");

			// Check FakeDeviceCompute counters: no hidden syncs, no uploads during `rerand::prove`,
			// and exact `exec` counts.
			assert_eq!(after.hidden_syncs, 0, "at ({log_and}, {log_zs:?})");
			assert_eq!(after.h2d_calls, before.h2d_calls, "at ({log_and}, {log_zs:?})");
			assert_eq!(after.h2d_elems, before.h2d_elems, "at ({log_and}, {log_zs:?})");
			let expected_execs = 1 + log_zs.iter().sum::<usize>() + log_zs.len();
			assert_eq!(after.execs, expected_execs, "at ({log_and}, {log_zs:?})");
		}
	}
}

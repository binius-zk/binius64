// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use std::ops::Deref;

use binius_alloc::Allocator;
use binius_compute_fast::{BitAxisFolder, FastCompute};
use binius_core::word::Word;
use binius_field::{BinaryField, PackedField, Rijndael8b as B8};
use binius_ip_prover::sumcheck::{common::MleCheckProver, quadratic_mlecheck_prover};
use binius_math::{BinarySubspace, univariate::EvaluationDomain};
use binius_verifier::{
	config::PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES, protocols::bitand::ROWS_PER_HYPERCUBE_VERTEX,
};

use super::sumcheck_round_messages;

/// Prover for the univariate-skip round of the AND constraint reduction.
///
/// It computes the round message over the two operand columns, then folds the columns at the
/// verifier's challenge into the MLE-check summand.
///
/// See [`binius_verifier::protocols::bitand`] for the protocol specification.
///
/// The columns are generic over their backing store `Data` (anything that dereferences to
/// `[Word]`), so callers can supply pooled buffers ([`PoolVec`](binius_alloc::PoolVec)) or plain
/// `Vec<Word>` interchangeably.
pub struct UnivariateRoundProver<F, Data>
where
	F: BinaryField,
{
	log_words: usize,
	first_col: Data,
	second_col: Data,
	big_field_zerocheck_challenges: Vec<F>,
	univariate_round_message: [F; ROWS_PER_HYPERCUBE_VERTEX],
	univariate_round_message_domain: BinarySubspace<F>,
}

impl<F, Data> UnivariateRoundProver<F, Data>
where
	F: BinaryField + From<B8>,
	Data: Deref<Target = [Word]>,
{
	/// Computes the univariate-skip message over the two operand columns.
	///
	/// The message holds the evaluations of the univariate round polynomial R₀(Z), which encodes
	/// the AND constraint across the oblong dimension.
	///
	/// The C operand of the AND constraint `A & B ^ C = 0` is not an input.
	/// The prover derives it word-by-word as `A & B`.
	///
	/// # Why deriving C is sound
	///
	/// - A satisfying witness makes `C = A & B` hold on every row.
	/// - Folding is F2-linear on word bits.
	/// - Equal words therefore fold to equal field elements.
	/// - So an honest prover emits the exact same transcript as with an explicit C column.
	/// - A cheating witness is still rejected.
	/// - The shift reduction later checks the claimed C evaluation against the committed witness.
	///
	/// # Arguments
	///
	/// * `log_words` - Base-2 logarithm of the constraint axis's length
	/// * `first_col` - The oblong multilinear polynomial A in the AND constraint A & B ^ C = 0
	/// * `second_col` - The oblong multilinear polynomial B in the AND constraint
	/// * `big_field_zerocheck_challenges` - Challenges Z_{k+1},...,Zₙ in the large field `F`
	/// * `prover_message_domain` - The domain for evaluating the univariate polynomial
	///
	/// The two columns must have equal length, at most `1 << log_words`. A column shorter than the
	/// axis has its remaining rows read as zero, in both the round-1 message and the fold; the
	/// reduction skips them rather than working over them.
	///
	/// # Implementation Details
	///
	/// This function:
	/// 1. Computes the equality indicator polynomial from the big field challenges
	/// 2. Uses the NTT lookup to efficiently compute the univariate polynomial evaluations
	/// 3. Caches these evaluations for later use in the [`round_message`](Self::round_message)
	///    method
	pub fn compute_message<P, A>(
		log_words: usize,
		first_col: Data,
		second_col: Data,
		big_field_zerocheck_challenges: Vec<F>,
		prover_message_domain: &BinarySubspace<B8>,
		compute: &FastCompute<P, A>,
	) -> Self
	where
		P: PackedField<Scalar = F>,
		A: Allocator,
	{
		let univariate_round_message = tracing::debug_span!("Compute univariate round message")
			.in_scope(|| {
				sumcheck_round_messages::univariate_round_message_extension_domain(
					log_words,
					&first_col,
					&second_col,
					&big_field_zerocheck_challenges,
					prover_message_domain,
					compute,
				)
			});

		Self {
			log_words,
			first_col,
			second_col,
			univariate_round_message,
			big_field_zerocheck_challenges,
			univariate_round_message_domain: prover_message_domain.isomorphic(),
		}
	}

	/// The message to send: R₀(Z) on the extension domain.
	///
	/// These are exactly `ROWS_PER_HYPERCUBE_VERTEX` field elements that represent R₀(Z) for Z in
	/// the upper half of the univariate domain. [`compute_message`](Self::compute_message)
	/// computes them; this method returns the cached result.
	pub const fn round_message(&self) -> &[F; ROWS_PER_HYPERCUBE_VERTEX] {
		&self.univariate_round_message
	}

	/// The univariate round polynomial at `challenge`: the claim the multilinear rounds prove.
	///
	/// The polynomial is zero on the base half of the domain, and the round message holds its
	/// evaluations on the upper half.
	pub fn univariate_claim(&self, challenge: F) -> F {
		let mut coeffs = vec![F::ZERO; 2 * ROWS_PER_HYPERCUBE_VERTEX];
		coeffs[ROWS_PER_HYPERCUBE_VERTEX..].copy_from_slice(&self.univariate_round_message);
		self.univariate_round_message_domain
			.extrapolate(&coeffs, &challenge)
	}

	/// Folds A, B and the derived C = A & B at the univariate challenge.
	///
	/// Returns the MLE-check summand over the ℓ_and constraint variables, at the zerocheck point.
	/// Fixing Z to `challenge` reduces the oblong multilinears to standard multilinears over the
	/// remaining variables, and the returned prover proves the sumcheck claim:
	/// R₀(z) = ∑_{X₀,...,Xₙ₋₁ ∈ {0,1}} (A(z,X₀,...,Xₙ₋₁)·B(z,X₀,...,Xₙ₋₁) -
	/// C(z,X₀,...,Xₙ₋₁))·eq(X₀,...,Xₙ₋₁; r₀,...,rₙ₋₁)
	///
	/// The folded columns are allocated through `compute`, which the returned prover borrows.
	///
	/// # Process
	///
	/// 1. Creates a fold lookup table over the univariate domain of the round message
	/// 2. Folds A, B, and the derived C = A & B at Z = challenge, in one fused pass
	/// 3. Combines the zerocheck challenges (small field + big field)
	/// 4. Evaluates the univariate polynomial at the challenge to get the sumcheck claim
	/// 5. Constructs the AND reduction sumcheck prover with the folded multilinears
	pub fn fold<'alloc, PChallenge: PackedField<Scalar = F>, A: Allocator>(
		self,
		compute: &'alloc FastCompute<PChallenge, A>,
		challenge: F,
	) -> impl MleCheckProver<F> + 'alloc {
		let alloc = compute.alloc_ref();
		let claim = self.univariate_claim(challenge);
		let round_message_domain = &self.univariate_round_message_domain;
		let univariate_domain = round_message_domain.reduce_dim(round_message_domain.dim() - 1);
		let lagrange_evals = univariate_domain.lagrange_evals(&challenge);
		let folder = BitAxisFolder::new(&lagrange_evals);

		let proving_polys =
			folder.fold_bitand_operands::<PChallenge, _>(alloc, &self.first_col, &self.second_col);

		let upcasted_small_field_challenges = PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES
			.iter()
			.copied()
			.take(self.log_words)
			.map(F::from);

		let verifier_field_zerocheck_challenges = upcasted_small_field_challenges
			.chain(self.big_field_zerocheck_challenges)
			.collect::<Vec<_>>();

		quadratic_mlecheck_prover(
			alloc,
			proving_polys,
			|[a, b, c]| a * b - c,
			|[a, b, _]| a * b,
			verifier_field_zerocheck_challenges,
			claim,
		)
	}
}

#[cfg(test)]
mod test {
	use std::{iter, iter::repeat_with};

	use binius_compute::Compute;
	use binius_compute_fast::FastCompute;
	use binius_core::word::Word;
	use binius_field::{Rijndael8b, arch::OptimalPackedB128};
	use binius_math::{
		BinarySubspace, multilinear::evaluate::evaluate, univariate::EvaluationDomain,
	};
	use binius_transcript::ProverTranscript;
	use binius_verifier::{
		config::{B128, StdChallenger},
		protocols::bitand::{AndCheckOutput, SKIPPED_VARS},
		reduction::verify_bitand_reduction,
	};
	use rand::prelude::*;

	use crate::protocols::bitand::prove;

	fn random_words(log_num_words: usize, mut rng: impl Rng) -> Vec<Word> {
		repeat_with(|| Word(rng.random()))
			.take(1 << log_num_words)
			.collect()
	}

	#[test]
	fn test_transcript_prover_verifies() {
		let mut prover_challenger = ProverTranscript::new(StdChallenger::default());
		let log_num_rows = 6;
		let mut rng = StdRng::seed_from_u64(0);

		let first_mlv = random_words(log_num_rows, &mut rng);
		let second_mlv = random_words(log_num_rows, &mut rng);
		// The prover receives only the A and B columns.
		// This materialized C = A & B feeds only the verifier-side fold check at the end.
		let third_mlv: Vec<Word> = iter::zip(&first_mlv, &second_mlv)
			.map(|(&a, &b)| a & b)
			.collect();

		// Agreed-upon proof parameter
		let prover_message_domain = BinarySubspace::<Rijndael8b>::with_dim(SKIPPED_VARS + 1);
		let verifier_message_domain = prover_message_domain.isomorphic();

		let compute = FastCompute::<OptimalPackedB128>::new();
		let prove_output = prove::<_, B128, OptimalPackedB128, _, _>(
			[first_mlv.clone(), second_mlv.clone()],
			&[],
			&mut prover_challenger,
			&compute,
		);

		let mut verifier_challenger = prover_challenger.into_verifier();
		let verify_output = verify_bitand_reduction(
			log_num_rows,
			&verifier_message_domain,
			&[],
			&mut verifier_challenger,
		)
		.unwrap();

		assert_eq!(prove_output, verify_output);

		let AndCheckOutput {
			z_challenge,
			rerand,
		} = verify_output;
		let [a_eval, b_eval, c_eval] = rerand.bitand_evals;
		let eval_point = rerand.eval_point;

		let verifier_univariate_domain = verifier_message_domain.reduce_dim(SKIPPED_VARS);

		let one_bit_mlvs = [first_mlv, second_mlv, third_mlv];

		let verifier_lagrange_evals =
			<[B128; Word::BITS]>::try_from(verifier_univariate_domain.lagrange_evals(&z_challenge))
				.unwrap();
		let scalar_compute = FastCompute::<B128>::new();
		let word_slices = one_bit_mlvs.each_ref().map(Vec::as_slice);
		let folded_cols = scalar_compute
			.exec(scalar_compute.fold_words_batch(&word_slices, &verifier_lagrange_evals));
		for (folded, eval) in iter::zip(&folded_cols, [a_eval, b_eval, c_eval]) {
			assert_eq!(evaluate(folded, &eval_point), eval);
		}
	}
}

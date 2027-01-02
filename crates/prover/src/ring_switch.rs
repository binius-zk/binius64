// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use std::{array, iter, mem::MaybeUninit, ops::Deref};

use binius_alloc::{Allocator, VecLike};
use binius_compute_fast::FastCompute;
use binius_core::word::Word;
use binius_field::{
	ExtensionField, Field, PackedField,
	linear_transformation::{
		BytewiseLookupTransformationFactory, InputWrappingTransformationFactory,
		LinearTransformationFactory, OutputWrappingTransformationFactory, Transformation,
	},
	packed_extension,
};
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{bivariate_product_prover, prove_single},
};
use binius_math::{
	FieldBuffer, FieldSlice, FieldVec, inner_product::inner_product_packed,
	multilinear::eq::eq_ind_zero, tensor_algebra::TensorAlgebra,
};
use binius_utils::{
	checked_arithmetics::log2_ceil_usize,
	rayon::{
		prelude::*,
		task_size::{IndexedParallelIteratorExt, WorkPerItem},
	},
};
use binius_verifier::{
	config::{B1, B128, LOG_WORDS_PER_ELEM},
	protocols::shift::evaluate_words_mle,
};
use itertools::izip;

use crate::{
	bit_matrix::{ColumnSums, LOG_WEIGHTS_PER_TABLE, RowFoldTables},
	main_chip::pack_witness,
	tensor_expand_to_host,
};

/// Base-2 log of the low-factor length the tensor split targets.
///
/// The row fold consumes a chunk of as many rows as a row has columns.
/// So the low factor spans exactly that many rows.
/// For 128 columns that is 16 tables of 256 field elements, or 64 KiB.
/// That footprint stays resident in a performance core's L1 data cache across every hi-block.
/// A wider factor needs proportionally more tables and starts missing that cache.
pub const LOG_SPLIT_BLOCK: usize = <B128 as ExtensionField<B1>>::LOG_DEGREE;

/// Number of subset-sum tables one chunk of the split fold uses.
const N_ROW_TABLES: usize = 1 << (LOG_SPLIT_BLOCK - LOG_WEIGHTS_PER_TABLE);

/// Folds the 1-bit rows of a matrix against an equality tensor supplied as two factors.
///
/// # Overview
///
/// The equality tensor over `n_lo + n_hi` coordinates factors along any coordinate split:
///
/// ```text
///     tensor[hi << n_lo | lo] = eq_lo[lo] * eq_hi[hi]
/// ```
///
/// Multiplication distributes over the sum, so the fold regroups exactly:
///
/// ```text
///     sum_x tensor[x] * row[x]
///       = sum_hi eq_hi[hi] * ( sum_lo eq_lo[lo] * row[hi, lo] )
/// ```
///
/// Each block of the matrix folds against the low factor alone.
/// Its result is then scaled once by that block's high-factor entry and merged.
/// Field addition and multiplication are exact.
/// So the result is bit-identical to folding against the materialized tensor.
///
/// # Why the factored form is faster
///
/// Both effects follow from the tables covering only the low factor, so being built once.
///
/// Memory traffic:
///
/// - The full tensor is never written or read, so only the matrix streams through.
/// - Folding against a materialized tensor reads one tensor entry per row alongside it.
/// - That doubles the stream for the same arithmetic.
///
/// Lookup count:
///
/// - A table built once costs nothing per row, so it can cover eight rows instead of four.
/// - Eight-row groups halve the lookups and accumulator updates.
/// - Those updates are what the fold is bound on, not arithmetic or bandwidth.
/// - A table rebuilt per group cannot widen: 256 entries per group costs more than it saves.
///
/// The price is one multiply per row, to scale each block by its high-factor entry.
///
/// # Preconditions
///
/// * The matrix must have as many rows as the two factors have entries together.
/// * A block must cover a whole number of packed elements, so the chunking below aligns. The
///   exception is a matrix that fits inside one packed element, which is a single block.
/// * The low factor must span at most one row fold chunk, which is 128 rows.
pub fn fold_1b_rows_for_b128_split<P, Data>(
	mat: &FieldBuffer<P, Data>,
	eq_lo: &FieldBuffer<B128>,
	eq_hi: &FieldBuffer<B128>,
) -> FieldBuffer<B128>
where
	P: PackedField<Scalar = B128>,
	Data: Deref<Target = [P]>,
{
	let log_scalar_bit_width = <B128 as ExtensionField<B1>>::LOG_DEGREE;
	assert_eq!(mat.log_len(), eq_lo.log_len() + eq_hi.log_len()); // precondition
	assert!(eq_lo.log_len() >= P::LOG_WIDTH || eq_hi.log_len() == 0); // precondition
	assert!(eq_lo.log_len() <= LOG_SPLIT_BLOCK); // precondition

	// One subset-sum table per group of eight rows, built once and reused by every hi-block.
	// A low factor shorter than a full block leaves the trailing weights zero.
	// So every row past its end is weighted zero, whatever bits that row holds:
	// rows past the end of a block read as zero, and a matrix narrower than one packed
	// element leaves lanes that are not rows at all.
	let lo_tables = RowFoldTables::<B128, N_ROW_TABLES>::new(eq_lo.as_ref());

	// A sub-width low factor still occupies its one packed element, so the block is that element.
	let block_packed_len = 1 << eq_lo.log_len().saturating_sub(P::LOG_WIDTH);

	(mat.as_ref().par_chunks(block_packed_len), eq_hi.as_ref().par_iter())
		.into_par_iter()
		.fold(
			|| FieldBuffer::zeros(log_scalar_bit_width),
			|mut acc, (mat_block, &eq_hi_val)| {
				// Fold this block against the low factor alone:
				//
				//     block[col] = sum_lo eq_lo[lo] * bit_col(mat_block[lo])
				//
				// A matrix row is 128 single-bit columns, which is one full-width packed row.
				let mut rows = P::iter_slice(mat_block);
				let mut sums = ColumnSums::zero();

				// Gather each group's rows out of the packed elements they sit in, lazily, so a
				// group is folded as soon as it is complete.
				// Rows past the end of the block stay zero, and lanes past the last row carry
				// weight zero, so neither contributes.
				// A field element and a 128-bit row of single-bit scalars share one underlier, so
				// each view is free.
				lo_tables.fold_into(
					iter::repeat_with(|| {
						array::from_fn(|_| {
							rows.next()
								.map(packed_extension::cast_base::<B1, _>)
								.unwrap_or_default()
						})
					})
					.take(N_ROW_TABLES),
					&mut sums,
				);

				// Scale by this block's high-factor entry and merge.
				// That is 128 multiplies per block, one per row.
				sums.add_scaled_to(eq_hi_val, acc.as_mut());
				acc
			},
		)
		// A merge seeded with a partial that already exists never touches a buffer of zeros.
		// An identity would allocate and zero one accumulator per merge, then add all of it.
		.reduce_with(|mut lhs, rhs| {
			for (lhs_i, &rhs_i) in izip!(lhs.as_mut(), rhs.as_ref()) {
				*lhs_i += rhs_i;
			}
			lhs
		})
		// An empty matrix yields no partials at all, and folds to zero.
		.unwrap_or_else(|| FieldBuffer::zeros(log_scalar_bit_width))
}

/// Builds the ring-switching equality indicator directly from the tensor's two factors.
///
/// # Overview
///
/// The indicator is the suffix equality tensor, folded bitwise by the row-batching query.
/// Expanding that tensor and then folding it would read and rewrite a whole `2^n` buffer.
/// This route produces each entry in one pass instead:
///
/// ```text
///     out[hi << n_lo | lo] = fold(eq_lo[lo] * eq_hi[hi])
/// ```
///
/// Entries at and above `n` are zero and are never computed.
///
/// The tensor expansion already costs one multiply per entry.
/// So the fused product changes no operation count.
/// It removes one full read pass and one full write pass over the `2^n` buffer.
///
/// ## Arguments
///
/// * `alloc` - the allocator the returned indicator is drawn from
/// * `n` - the number of leading entries computed; the rest are zero
/// * `eq_lo` - the low tensor factor
/// * `eq_hi` - the high tensor factor
/// * `row_batch_query` - the vector every entry is folded bitwise by
///
/// ## Preconditions
///
/// * `row_batch_query.len()` must equal 128, the extension degree of B128 over B1
/// * `n <= 2^(eq_lo.log_len() + eq_hi.log_len())`
/// * A block must cover a whole number of packed elements, so the chunking below aligns. The
///   exception is an output that fits inside one packed element, which is a single block.
pub fn rs_eq_ind_from_factors<A, P>(
	alloc: &A,
	n: usize,
	eq_lo: &FieldBuffer<B128>,
	eq_hi: &FieldBuffer<B128>,
	row_batch_query: &FieldBuffer<B128>,
) -> FieldVec<P, A>
where
	A: Allocator,
	P: PackedField<Scalar = B128>,
{
	assert!(eq_lo.log_len() >= P::LOG_WIDTH || eq_hi.log_len() == 0); // precondition
	assert_eq!(row_batch_query.log_len(), <B128 as ExtensionField<B1>>::LOG_DEGREE); // precondition

	// The bitwise fold that maps a tensor entry to its indicator entry, shared by every block.
	let transform = OutputWrappingTransformationFactory::new(
		InputWrappingTransformationFactory::new(BytewiseLookupTransformationFactory),
	)
	.create(row_batch_query.as_ref());

	let log_len = eq_lo.log_len() + eq_hi.log_len();
	assert!(n <= 1 << log_len); // precondition
	let packed_len = 1usize << log_len.saturating_sub(P::LOG_WIDTH);
	let block_packed_len = 1 << eq_lo.log_len().saturating_sub(P::LOG_WIDTH);

	// The blocks holding an entry below `n` are computed; the rest are filled with zeros.
	let lo_len = eq_lo.as_ref().len();
	let n_live_blocks = n.div_ceil(lo_len);
	let block_vals = eq_hi.as_ref()[..n_live_blocks]
		.par_iter()
		.enumerate()
		.map(|(hi, &eq_hi_val)| Some((n.min((hi + 1) * lo_len) - hi * lo_len, eq_hi_val)))
		.chain(binius_utils::rayon::iter::repeat_n(None, eq_hi.as_ref().len() - n_live_blocks));

	// The buffer is written exactly once, block by block, so it starts uninitialized.
	let mut out = alloc.alloc::<P>(packed_len);
	(out.spare_capacity_mut()[..packed_len].par_chunks_mut(block_packed_len), block_vals)
		.into_par_iter()
		.for_each(|(out_block, block_val)| {
			let Some((n_live, eq_hi_val)) = block_val else {
				out_block.fill(MaybeUninit::new(P::zero()));
				return;
			};

			// Each slot holds P::WIDTH consecutive entries of this hi-block.
			// Every entry below `n` is one product of the two factors, folded and written once.
			let entry = |lo: B128| transform.transform(&(lo * eq_hi_val));
			// `as_chunks` needs a const width, which a generic `P::WIDTH` is not.
			#[allow(clippy::chunks_exact_to_as_chunks)]
			let lo_chunks = eq_lo.as_ref()[..n_live].chunks_exact(P::WIDTH);
			let dangling = lo_chunks.remainder();
			let (full, rest) = out_block.split_at_mut(n_live / P::WIDTH);
			for (slot, lo_chunk) in iter::zip(full, lo_chunks) {
				slot.write(P::from_fn(|j| entry(lo_chunk[j])));
			}

			// A dangling element, at `n` or in a sub-width output, has its lanes past the last
			// entry filled with zeros rather than left undefined. So do the slots after it.
			let mut rest = rest.iter_mut();
			if !dangling.is_empty() {
				rest.next()
					.expect("a dangling entry has a slot")
					.write(P::from_scalars(dangling.iter().map(|&lo| entry(lo))));
			}
			for slot in rest {
				slot.write(P::zero());
			}
		});
	// SAFETY: the block partition covers all `packed_len` slots and every slot was written.
	unsafe { out.set_len(packed_len) };

	FieldBuffer::new(log_len, out)
}

/// Expands `point` into the two factors of its equality tensor scaled by `scale`, low factor
/// first.
///
/// The `2^n` tensor itself is never materialized: both consumers read the factors directly.
/// The low factor spans one row fold chunk, or the whole point when that is shorter. The scale
/// enters through the high factor.
fn expand_tensor_factors<A, P>(
	compute: &FastCompute<P, A>,
	point: &[B128],
	scale: B128,
) -> (FieldBuffer<B128>, FieldBuffer<B128>)
where
	A: Allocator,
	P: PackedField<Scalar = B128>,
{
	let (point_lo, point_hi) = point.split_at(point.len().min(LOG_SPLIT_BLOCK));
	// `point_lo` has at most `LOG_SPLIT_BLOCK` (= 7) coordinates, so running it sequentially avoids
	// waking the thread pool for a 128-element expansion.
	let eq_lo = tensor_expand_to_host(compute, point_lo);
	let mut eq_hi = tensor_expand_to_host(compute, point_hi);
	if scale != B128::ONE {
		eq_hi
			.par_iter_mut()
			.with_min_task(WorkPerItem::FieldMuls)
			.for_each(|elem| *elem *= scale);
	}
	(FieldBuffer::new(point_lo.len(), eq_lo), FieldBuffer::new(point_hi.len(), eq_hi))
}

/// Output of ring-switching prover.
pub struct RingSwitchOutput<A: Allocator, P: PackedField> {
	/// The ring-switching equality indicator MLE (transparent poly for BaseFold).
	pub rs_eq_ind: FieldVec<P, A>,
	/// The sumcheck claim.
	pub sumcheck_claim: P::Scalar,
}

/// Prove the ring-switching reduction.
///
/// Takes the packed witness and evaluation point from shift reduction, and:
/// 1. Computes partial evaluations s_hat_v
/// 2. Sends s_hat_v to verifier via channel
/// 3. Samples row-batching challenges
/// 4. Computes the ring-switching equality indicator and sumcheck claim
///
/// Returns the transparent polynomial and sumcheck claim for BaseFold.
///
/// ## Arguments
///
/// * `compute` - the compute backend the ring-switching equality indicator is drawn from
/// * `packed_witness` - the packed witness buffer (B1 polynomial packed into P elements), zero at
///   and above `n_pack`
/// * `n_pack` - the oracle's length; the indicator vanishes above it
/// * `eval_point` - the evaluation point from shift reduction
/// * `channel` - the prover channel for sending/sampling
///
/// The claim may span more coordinates than the packed witness, when the word-index space is wider
/// than the oracle. The witness is zero there, so the surplus coordinates contribute the scale
/// `c = Π (1 - r_j)`, which enters every tensor entry before the row-batching fold.
///
/// ## Preconditions
///
/// * `packed_witness.log_len() + log_packing <= eval_point.len()` where log_packing is the base-2
///   log of the extension degree of B128 over B1 (= 7)
/// * `n_pack <= 2^packed_witness.log_len()`
pub fn prove<A, P, Channel>(
	compute: &FastCompute<P, A>,
	packed_witness: FieldSlice<'_, P>,
	n_pack: usize,
	eval_point: &[B128],
	channel: &mut Channel,
) -> RingSwitchOutput<A, P>
where
	A: Allocator,
	P: PackedField<Scalar = B128>,
	Channel: IPProverChannel<B128>,
{
	let log_packing = <B128 as ExtensionField<B1>>::LOG_DEGREE;
	assert!(packed_witness.log_len() + log_packing <= eval_point.len());
	assert!(n_pack <= 1 << packed_witness.log_len());

	let (eval_point_suffix, surplus) = eval_point[log_packing..].split_at(packed_witness.log_len());
	let surplus_scale = eq_ind_zero(surplus);
	let (eq_lo, eq_hi) = tracing::debug_span!("Expand evaluation suffix query")
		.in_scope(|| expand_tensor_factors(compute, eval_point_suffix, surplus_scale));

	// Ring-switching partial evaluations (Method of Four Russians)
	let s_hat_v = tracing::debug_span!("Compute ring-switching partial evaluations")
		.in_scope(|| fold_1b_rows_for_b128_split(&packed_witness, &eq_lo, &eq_hi));
	channel.send_many(s_hat_v.as_ref());

	// Basis transpose
	let s_hat_u = TensorAlgebra::<B1, B128>::new(s_hat_v.as_ref().to_vec())
		.transpose()
		.elems;

	// Sample row-batching challenges
	let r_double_prime = channel.sample_many(log_packing);
	let eq_r_double_prime =
		FieldBuffer::new(log_packing, tensor_expand_to_host(compute, &r_double_prime));

	// GF(2^128) reduction is F2-linear, so it commutes with XOR.
	// Summing 128 wide products then reducing once matches reducing each term first.
	let sumcheck_claim = inner_product_packed::<B128, B128>(
		log_packing,
		s_hat_u.into_iter(),
		eq_r_double_prime.as_ref().iter().copied(),
	);

	// Compute ring-switching equality indicator (transparent poly), zero at and above `n_pack` so
	// it vanishes above the oracle. The fold is F2-linear, so this is the indicator of the
	// truncated tensor.
	let rs_eq_ind =
		tracing::debug_span!("Compute ring-switching equality indicator").in_scope(|| {
			rs_eq_ind_from_factors::<A, P>(
				compute.alloc_ref(),
				n_pack,
				&eq_lo,
				&eq_hi,
				&eq_r_double_prime,
			)
		});

	RingSwitchOutput {
		rs_eq_ind,
		sumcheck_claim,
	}
}

/// Proves the public segment's evaluation claim.
///
/// The shift closes over the public segment as a bit matrix, at `r_j` over the bit within a word
/// and the low coordinates of `r_y` over the word index. The verifier holds the segment but not
/// its bits, so the claim is stated here and reduced in two steps:
///
/// 1. a ring-switch onto the segment's packed form, leaving the claim `sum_x P(x) A(x)` against the
///    ring-switching indicator;
/// 2. a sumcheck over the packed segment's own variables, leaving one evaluation of each factor.
///
/// Nothing here is committed, so the verifier finishes on its own: it evaluates the packed
/// segment's multilinear from the words it holds, and the indicator from its succinct formula.
///
/// ## Arguments
///
/// * `compute` - the compute backend the packed segment and the indicator are drawn from
/// * `public_words` - the public segment, unpadded
/// * `r_j` - the bit-index challenges
/// * `r_y` - the word-index challenges, of which the segment spans the low ones
/// * `channel` - the prover channel for sending/sampling
///
/// ## Preconditions
///
/// * `r_y` must have at least as many coordinates as the packed segment spans words
pub fn prove_public_eval<A, P, Channel>(
	compute: &FastCompute<P, A>,
	public_words: &[Word],
	r_j: &[B128],
	r_y: &[B128],
	channel: &mut Channel,
) where
	A: Allocator,
	P: PackedField<Scalar = B128>,
	Channel: IPProverChannel<B128>,
{
	// The claim is over the packed segment, so it spans whole field elements: a segment shorter
	// than one still spans one, reading the words past its end as zero.
	let log_public_elems = log2_ceil_usize(public_words.len()).saturating_sub(LOG_WORDS_PER_ELEM);
	let r_y_public = &r_y[..log_public_elems + LOG_WORDS_PER_ELEM];

	channel.send_one(evaluate_words_mle::<B128, B128>(public_words, r_j, r_y_public));

	let packed = pack_witness::<P, _>(compute.alloc_ref(), log_public_elems, public_words)
		.expect("the element count is derived from the words being packed");
	let RingSwitchOutput {
		rs_eq_ind,
		sumcheck_claim,
	} = prove(
		compute,
		packed.as_view(),
		1 << log_public_elems,
		&[r_j, r_y_public].concat(),
		channel,
	);

	// The reduced claim is the sum of the two multilinears' product over the hypercube, which is
	// what the trace's opening hands to BaseFold. Here it is discharged by the sumcheck alone: the
	// final evaluations need no message, since the verifier computes both itself.
	let prover = bivariate_product_prover(compute.alloc_ref(), [packed, rs_eq_ind], sumcheck_claim);
	prove_single(prover, channel);
}

#[cfg(test)]
mod test {
	use binius_alloc::GlobalAllocator;
	use binius_field::{
		ExtensionField, Field, Ghash128b, PackedField, PackedGhash2x128b, PackedGhash4x128b,
		PackedSubfield, packed_extension,
	};
	use binius_hash::StdDigest;
	use binius_math::{
		FieldBuffer,
		inner_product::{inner_product_buffers, inner_product_subfield},
		multilinear::{eq::eq_ind_partial_eval, evaluate::evaluate_inplace},
		test_utils::{index_to_hypercube_point, random_field_buffer, random_scalars},
	};
	use binius_transcript::{ProverTranscript, fiat_shamir::HasherChallenger};
	use binius_verifier::{
		config::B1,
		ring_switch::{RingSwitchVerifyOutput, eval_rs_eq, verify},
	};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;

	type F = Ghash128b;

	// The row fold, written straight from its definition:
	//
	//     out[b] = sum_r eq[r] * bit_b(row r)
	//
	// Only the `eq.len()` rows the weights address take part.
	// Lanes past the last row of a sub-width buffer are not rows, so they never appear here.
	fn naive_fold_1b_rows<P: PackedField<Scalar = F>>(mat: &FieldBuffer<P>, eq: &[F]) -> Vec<F> {
		let mut out = vec![F::ZERO; <F as ExtensionField<B1>>::DEGREE];
		for (r, &weight) in eq.iter().enumerate() {
			let row = mat.get(r);
			for (bit, out_b) in iter::zip(ExtensionField::<B1>::iter_bases(&row), &mut out) {
				if bit == B1::ONE {
					*out_b += weight;
				}
			}
		}
		out
	}

	// The split fold must reproduce that definition at every legal split of the point.
	//
	//     split:  fold(mat, eq(lo), eq(hi)) with the tensor never materialized
	//
	// The matrix is random packed elements, so a sub-width buffer holds unrelated data in the
	// lanes past its last row. The fold must weight those zero and reach the same result.
	fn check_split_fold_matches_definition<P: PackedField<Scalar = F>>(log_len: usize, seed: u64) {
		let mut rng = StdRng::seed_from_u64(seed);
		let mat = random_field_buffer::<P>(&mut rng, log_len);
		let point: Vec<F> = random_scalars(&mut rng, log_len);

		let expected = naive_fold_1b_rows(&mat, eq_ind_partial_eval::<F>(&point).as_ref());

		// The low factor must cover whole packed elements, unless the matrix is one element.
		// The ceiling is the 128-row chunk the row fold consumes.
		for split_at in P::LOG_WIDTH.min(log_len)..=log_len.min(LOG_SPLIT_BLOCK) {
			let (point_lo, point_hi) = point.split_at(split_at);
			let eq_lo = eq_ind_partial_eval::<F>(point_lo);
			let eq_hi = eq_ind_partial_eval::<F>(point_hi);

			let split = fold_1b_rows_for_b128_split(&mat, &eq_lo, &eq_hi);
			assert_eq!(
				split.as_ref(),
				expected.as_slice(),
				"log_len={log_len}, split_at={split_at}"
			);
		}
	}

	#[test]
	fn test_split_fold_matches_definition() {
		// Row counts below, at and above one packed element, for each packing width.
		for (i, log_len) in [0, 1, 2, 6, 7, 8].into_iter().enumerate() {
			let seed = i as u64;
			check_split_fold_matches_definition::<F>(log_len, seed);
			check_split_fold_matches_definition::<PackedGhash2x128b>(log_len, seed);
			check_split_fold_matches_definition::<PackedGhash4x128b>(log_len, seed);
		}
	}

	// The indicator must match the verifier's succinct formula for the same polynomial.
	//
	//     out[i] = A(point, i)
	//
	// `eval_rs_eq` evaluates `A` through the tensor algebra, independently of how the prover
	// builds the buffer, so it pins the fused route at every legal split of the point.
	fn check_rs_eq_ind_from_factors<P: PackedField<Scalar = F>>(log_len: usize, seed: u64) {
		let mut rng = StdRng::seed_from_u64(seed);
		let point: Vec<F> = random_scalars(&mut rng, log_len);
		let row_batching_challenges: Vec<F> =
			random_scalars(&mut rng, <F as ExtensionField<B1>>::LOG_DEGREE);
		let row_batch_query = eq_ind_partial_eval::<F>(&row_batching_challenges);

		// The indicator has no chunk ceiling, so the low factor may span the whole point.
		for split_at in P::LOG_WIDTH.min(log_len)..=log_len {
			let (point_lo, point_hi) = point.split_at(split_at);
			let eq_lo = eq_ind_partial_eval::<F>(point_lo);
			let eq_hi = eq_ind_partial_eval::<F>(point_hi);

			// The full length, and a truncation that ends mid-block and mid-packed-element.
			for n in [1 << log_len, (1 << log_len) * 2 / 3] {
				let rs_eq_ind = rs_eq_ind_from_factors::<_, P>(
					&GlobalAllocator,
					n,
					&eq_lo,
					&eq_hi,
					&row_batch_query,
				);

				for index in 0..1 << log_len {
					let expected = eval_rs_eq::<F>(
						n,
						&point,
						&index_to_hypercube_point::<F>(log_len, index),
						row_batch_query.as_ref(),
					);
					assert_eq!(
						rs_eq_ind.get(index),
						expected,
						"split_at={split_at}, n={n}, index={index}"
					);
				}

				// A sub-width buffer's trailing lanes are not entries, and the sumcheck provers
				// downstream read them as zero, so the write must leave them zero.
				let trailing = rs_eq_ind.as_ref()[0].iter().skip(1 << log_len);
				assert!(
					trailing.take(P::WIDTH).all(|lane| lane == F::ZERO),
					"split_at={split_at}, n={n}"
				);
			}
		}
	}

	#[test]
	fn test_rs_eq_ind_from_factors() {
		// Entry counts below, at and above one packed element, for each packing width.
		for (i, log_len) in [0, 1, 2, 6, 7, 8].into_iter().enumerate() {
			let seed = i as u64;
			check_rs_eq_ind_from_factors::<F>(log_len, seed);
			check_rs_eq_ind_from_factors::<PackedGhash2x128b>(log_len, seed);
			check_rs_eq_ind_from_factors::<PackedGhash4x128b>(log_len, seed);
		}
	}

	#[test]
	fn test_out_of_range_evaluation() {
		let mut rng = StdRng::from_seed([0; 32]);

		// `eval_rs_eq` must agree with the indicator off the hypercube as well:
		//
		//     eval_rs_eq(z, x, q) = sum_i eq(x)[i] * rs_eq_ind[i]
		let n_vars_big_field = 3;

		// setup ring switch eq mle
		let z_vals: Vec<F> = random_scalars(&mut rng, n_vars_big_field);

		let row_batching_challenges: Vec<F> =
			random_scalars(&mut rng, <F as ExtensionField<B1>>::LOG_DEGREE);

		let row_batching_expanded_query: FieldBuffer<F> =
			eq_ind_partial_eval(&row_batching_challenges);

		let compute = FastCompute::<F>::new();
		let (eq_lo, eq_hi) = expand_tensor_factors(&compute, &z_vals, F::ONE);
		let rs_eq = rs_eq_ind_from_factors::<_, F>(
			&GlobalAllocator,
			1 << n_vars_big_field,
			&eq_lo,
			&eq_hi,
			&row_batching_expanded_query,
		);

		// out of range eval point
		let eval_point: Vec<F> = random_scalars(&mut rng, n_vars_big_field);

		// compare eval against inner product w/ eq ind mle of eval point

		let tensor_expanded_eval_point = eq_ind_partial_eval::<F>(&eval_point);
		let expected_eval = inner_product_buffers(&rs_eq, &tensor_expanded_eval_point);

		let actual_eval = eval_rs_eq::<F>(
			1 << n_vars_big_field,
			&z_vals,
			&eval_point,
			row_batching_expanded_query.as_ref(),
		);

		assert_eq!(expected_eval, actual_eval);
	}

	#[test]
	fn test_row_fold_composes_into_the_claim() {
		let mut rng = StdRng::seed_from_u64(0);

		type P = PackedGhash2x128b;

		// The prover's row fold and the verifier's partial evaluation compose into the claim:
		//
		//     <eq(point), bits>  ==  evaluate(s_hat_v, point[..log_degree])
		//
		// where `s_hat_v[b] = sum_r eq(point[log_degree..])[r] * bit_b(row r)`.
		// The low coordinates of the point index the bits within a row, the high ones the rows.
		let n = 10;
		let log_degree = <F as ExtensionField<B1>>::LOG_DEGREE;

		// A random B1 matrix of 2^(n + log_degree) bits, and a point over the same index space.
		let bit_matrix = random_field_buffer::<PackedSubfield<P, B1>>(&mut rng, n + log_degree);
		let eval_point: Vec<F> = random_scalars(&mut rng, n + log_degree);
		let (prefix, suffix) = eval_point.split_at(log_degree);

		// Reference: expand the whole point and contract it against every bit.
		let full_tensor = eq_ind_partial_eval::<F>(&eval_point);
		let expected = inner_product_subfield(
			PackedField::iter_slice(bit_matrix.as_ref()),
			PackedField::iter_slice(full_tensor.as_ref()),
		);

		// Prover route: fold the rows against the suffix factors, then evaluate at the prefix.
		// Viewing 128 single-bit scalars as one field element is a reinterpretation, so the rows
		// are the same memory.
		let mat = FieldBuffer::<P>::new(
			n,
			bit_matrix
				.as_ref()
				.iter()
				.map(|&bits_packed| packed_extension::cast_ext::<B1, P>(bits_packed))
				.collect(),
		);
		let compute = FastCompute::<P>::new();
		let (eq_lo, eq_hi) = expand_tensor_factors(&compute, suffix, F::ONE);
		let s_hat_v = fold_1b_rows_for_b128_split(&mat, &eq_lo, &eq_hi);

		assert_eq!(evaluate_inplace(s_hat_v, prefix), expected);
	}

	#[test]
	fn a_short_oracle_with_surplus_coordinates_ring_switches() {
		type P = PackedGhash2x128b;
		type StdChallenger = HasherChallenger<StdDigest>;

		// An oracle of 2^4 packed elements holding 11, claimed over a word-index space two
		// coordinates wider than the oracle.
		let (n_vars, n_pack, n_surplus) = (4, 11, 2);
		let log_degree = <F as ExtensionField<B1>>::LOG_DEGREE;
		let mut rng = StdRng::seed_from_u64(0);
		let mut witness = random_field_buffer::<P>(&mut rng, n_vars);
		for i in n_pack..1 << n_vars {
			witness.set(i, F::ZERO);
		}
		let eval_point: Vec<F> = random_scalars(&mut rng, log_degree + n_vars + n_surplus);

		// The claim is the witness bits over the wider space, where it is zero above the oracle.
		let (inner_point, surplus) = eval_point.split_at(log_degree + n_vars);
		let bits = PackedField::iter_slice(witness.as_ref())
			.flat_map(|elem| ExtensionField::<B1>::iter_bases(&elem).collect::<Vec<_>>());
		let tensor = eq_ind_partial_eval::<F>(inner_point);
		let evaluation_claim = iter::zip(bits, tensor.iter_scalars())
			.map(|(bit, weight)| weight * bit)
			.sum::<F>()
			* surplus.iter().map(|&r| F::ONE - r).product::<F>();

		let compute = FastCompute::<P>::new();
		let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
		let RingSwitchOutput {
			rs_eq_ind,
			sumcheck_claim,
		} = prove(&compute, witness.as_view(), n_pack, &eval_point, &mut prover_transcript);

		let mut verifier_transcript = prover_transcript.into_verifier();
		let RingSwitchVerifyOutput {
			eq_r_double_prime,
			sumcheck_claim: verifier_claim,
		} = verify(evaluation_claim, &eval_point, &mut verifier_transcript).unwrap();

		assert_eq!(verifier_claim, sumcheck_claim);
		assert_eq!(inner_product_buffers(&witness, &rs_eq_ind), sumcheck_claim);
		assert!(
			rs_eq_ind
				.iter_scalars()
				.skip(n_pack)
				.all(|value| value == F::ZERO)
		);

		// The verifier's succinct indicator agrees with the prover's buffer off the hypercube.
		let query: Vec<F> = random_scalars(&mut rng, n_vars);
		assert_eq!(
			eval_rs_eq(n_pack, &eval_point[log_degree..], &query, &eq_r_double_prime),
			inner_product_buffers(&rs_eq_ind, &eq_ind_partial_eval::<P>(&query)),
		);
	}
}

// Copyright 2026 The Binius Developers

//! Scalar reference implementations shared by the backends.

use std::ops::Mul;

use binius_core::word::Word;
use binius_field::{Field, FieldOps};
use binius_math::multilinear::eq::eq_ind_partial_eval_scalars;

use crate::PairKernel;

/// Sums `kernel` over the pairs `range`, with `get(col, i)` giving the `(lo, hi)` entries. Each
/// output is weighted by `eq[i]` if given. Buffers are allocated once per call.
pub fn reduce_pairs<F, T, K>(
	kernel: &K,
	range: std::ops::Range<usize>,
	get: impl Fn(usize, usize) -> (T, T),
	eq: Option<&[F]>,
) -> Vec<T>
where
	F: Field,
	T: FieldOps<Scalar = F> + Mul<F, Output = T>,
	K: PairKernel<F>,
{
	let (mut lo, mut hi) = (vec![T::zero(); kernel.n_in()], vec![T::zero(); kernel.n_in()]);
	let mut scratch = vec![T::zero(); kernel.scratch()];
	let mut out = vec![T::zero(); kernel.n_out()];
	let mut acc = vec![T::zero(); kernel.n_out()];
	for i in range {
		for c in 0..kernel.n_in() {
			(lo[c], hi[c]) = get(c, i);
		}
		kernel.map(&lo, &hi, &mut scratch, &mut out);
		for (a, o) in acc.iter_mut().zip(&out) {
			*a += eq.map_or_else(|| o.clone(), |eq| o.clone() * eq[i]);
		}
	}
	acc
}

/// The `log_len` `n` of the pairs a round reduces after folding. Panics if the columns differ
/// in length (see [`crate::Compute::fold_pair_map_reduce`]).
pub fn round_log_len(log_lens: &[usize], fold: bool) -> usize {
	let max = log_lens.iter().copied().max().expect("no columns");
	assert!(max > usize::from(fold), "columns are too short to reduce");
	assert!(log_lens.iter().all(|&l| l == max), "columns have different log_len: {log_lens:?}");
	max - usize::from(fold)
}

/// Sums `kernel` over the pairs of the given (already folded) columns, eq-weighted if given.
pub fn pair_map_reduce<F: Field, K: PairKernel<F>>(
	cols: &[&[F]],
	eq_point: Option<&[F]>,
	kernel: &K,
) -> Vec<F> {
	assert_eq!(cols.len(), kernel.n_in());
	let log_lens: Vec<usize> = cols.iter().map(|c| c.len().ilog2() as usize).collect();
	let log_n = round_log_len(&log_lens, false);
	let n = 1 << log_n;
	let eq = eq_point.map(|p| {
		assert_eq!(p.len() + 1, log_n, "eq_point must have n - 1 coordinates");
		eq_ind_partial_eval_scalars(p)
	});
	reduce_pairs(kernel, 0..n / 2, |c, i| (cols[c][i], cols[c][i + n / 2]), eq.as_deref())
}

/// Binds the highest variable of `col` to `r`.
pub fn fold_highest_var<F: Field>(col: &mut Vec<F>, r: F) {
	let half = col.len() / 2;
	for i in 0..half {
		let (lo, hi) = (col[i], col[i + half]);
		col[i] = lo + r * (hi - lo);
	}
	col.truncate(half);
}

/// See [`crate::Compute::fold_words`].
pub fn fold_words<F: Field>(words: &[Word], weights: &[F; Word::BITS]) -> Vec<F> {
	let mut out: Vec<F> = words
		.iter()
		.map(|w| {
			(0..Word::BITS)
				.filter(|&b| w.extract_bit(b))
				.map(|b| weights[b])
				.sum()
		})
		.collect();
	out.resize(out.len().next_power_of_two(), F::ZERO);
	out
}

// Copyright 2026 The Binius Developers

//! The obviously-correct single-threaded backend over `Vec<F>`, plus shared scalar reference
//! helpers imported by other backends.

use std::{iter, ops::Mul};

use binius_core::word::Word;
use binius_field::{BinaryField, Field, FieldOps};
use binius_math::{
	inner_product::inner_product,
	line::extrapolate_line,
	multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate_inplace_scalars},
};

use crate::{Column, Compute, Lazy, PairKernel};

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
/// in length (see [`Compute::fold_pair_map_reduce`]).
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
		col[i] = extrapolate_line(col[i], col[i + half], r);
	}
	col.truncate(half);
}

/// See [`Compute::fold_words`].
pub fn fold_words<F: Field>(words: &[Word], weights: &[F; Word::BITS]) -> Vec<F> {
	let mut out: Vec<F> = words
		.iter()
		.map(|w| {
			weights
				.iter()
				.enumerate()
				.filter(|&(b, _)| w.extract_bit(b))
				.map(|(_, &weight)| weight)
				.sum()
		})
		.collect();
	out.resize(out.len().next_power_of_two(), F::ZERO);
	out
}

fn view<'x, F>(col: &'x Column<Vec<F>, &[F]>) -> &'x [F] {
	match col {
		Column::Owned(v) => v,
		Column::Borrowed(s) => s,
	}
}

/// Binds the highest variable of `col`, returning a half-size owned buffer.
fn fold_col_owned<F: BinaryField>(col: Column<Vec<F>, &[F]>, r: F) -> Vec<F> {
	match col {
		Column::Owned(mut v) => {
			fold_highest_var(&mut v, r);
			v
		}
		Column::Borrowed(s) => {
			let half = s.len() / 2;
			iter::zip(&s[..half], &s[half..])
				.map(|(&lo, &hi)| extrapolate_line(lo, hi, r))
				.collect()
		}
	}
}

/// Binds the highest variable of `col` in place; a borrowed column becomes a fresh owned one.
fn fold_col<F: BinaryField>(col: &mut Column<Vec<F>, &[F]>, r: F) {
	match col {
		Column::Owned(v) => fold_highest_var(v, r),
		Column::Borrowed(s) => {
			let half = s.len() / 2;
			*col = Column::Owned(
				iter::zip(&s[..half], &s[half..])
					.map(|(&lo, &hi)| extrapolate_line(lo, hi, r))
					.collect(),
			);
		}
	}
}

/// Scalar, single-threaded backend. Futures are closures run on `exec`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceCompute;

impl<F: BinaryField> Compute<F> for ReferenceCompute {
	type FieldVec = Vec<F>;
	type FieldSlice<'a> = &'a [F];
	type WordVec = Vec<Word>;
	type WordSlice<'a> = &'a [Word];
	type Future<'a, T: Send + 'a> = Lazy<'a, T>;

	fn copy_field_from_host(&self, values: &[F]) -> Vec<F> {
		assert!(values.len().is_power_of_two());
		values.to_vec()
	}

	fn copy_words_from_host(&self, words: &[Word]) -> Vec<Word> {
		words.to_vec()
	}

	fn as_slice<'a>(&self, v: &'a Vec<F>) -> &'a [F] {
		v
	}

	fn as_word_slice<'a>(&self, v: &'a Vec<Word>) -> &'a [Word] {
		v
	}

	fn to_host<'a>(&self, v: Column<Vec<F>, &'a [F]>) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		Box::new(move || match v {
			Column::Owned(v) => v,
			Column::Borrowed(s) => s.to_vec(),
		})
	}

	fn tensor_expand<'a>(&self, point: &'a [F]) -> Lazy<'a, Vec<F>> {
		Box::new(move || eq_ind_partial_eval_scalars(point))
	}

	fn inner_product<'a>(&self, a: &'a [F], b: &'a [F]) -> Lazy<'a, F>
	where
		Self: 'a,
	{
		Box::new(move || inner_product(a.iter().copied(), b.iter().copied()))
	}

	fn evaluate_multilinear<'a>(&self, mle: &'a [F], point: &'a [F]) -> Lazy<'a, F> {
		Box::new(move || evaluate_inplace_scalars(mle.to_vec(), point))
	}

	fn fold_words<'a>(&self, words: &'a [Word], weights: &[F; Word::BITS]) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		let weights = *weights;
		Box::new(move || fold_words(words, &weights))
	}

	fn fold_highest_var<'a>(&self, col: Column<Vec<F>, &'a [F]>, r: F) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		Box::new(move || fold_col_owned(col, r))
	}

	fn fold_pair_map_reduce<'a, 's: 'a, K: PairKernel<F> + 'a>(
		&self,
		cols: &'a mut [Column<Vec<F>, &'s [F]>],
		r: Option<F>,
		eq_point: Option<&'a [F]>,
		kernel: K,
	) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		Box::new(move || {
			let log_lens: Vec<usize> = cols
				.iter()
				.map(|c| view(c).len().ilog2() as usize)
				.collect();
			round_log_len(&log_lens, r.is_some());
			if let Some(r) = r {
				cols.iter_mut().for_each(|col| fold_col(col, r));
			}
			let views: Vec<&[F]> = cols.iter().map(|c| view(c)).collect();
			pair_map_reduce(&views, eq_point, &kernel)
		})
	}

	fn join<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Lazy<'a, A>,
		b: Lazy<'a, B>,
	) -> Lazy<'a, (A, B)> {
		Box::new(move || (a(), b()))
	}

	fn join_all<'a, T: Send + 'a>(&self, futures: Vec<Lazy<'a, T>>) -> Lazy<'a, Vec<T>> {
		Box::new(move || futures.into_iter().map(|f| f()).collect())
	}

	fn then<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Lazy<'a, A>,
		f: impl FnOnce(A) -> Lazy<'a, B> + Send + 'a,
	) -> Lazy<'a, B> {
		Box::new(move || f(a())())
	}

	fn exec<'a, T: Send + 'a>(&self, f: Lazy<'a, T>) -> T {
		f()
	}
}

// Copyright 2026-2027 The Binius Developers

//! The obviously-correct single-threaded backend over `Vec<F>`, plus shared scalar reference
//! helpers imported by other backends.

use std::iter;

use binius_core::word::Word;
use binius_field::{BinaryField, Field};
use binius_math::{
	inner_product::inner_product,
	line::extrapolate_line,
	multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate_inplace_scalars},
};

use crate::{BoundComposition, Column, Compute, Lazy};

/// The `log_len` `n` of the pairs a round reduces after folding. Panics if the columns differ
/// in length (see [`Compute::fold_pair_map_reduce`]).
pub fn round_log_len(log_lens: &[usize], fold: bool) -> usize {
	let max = log_lens.iter().copied().max().expect("no columns");
	assert!(max > usize::from(fold), "columns are too short to reduce");
	assert!(log_lens.iter().all(|&l| l == max), "columns have different log_len: {log_lens:?}");
	max - usize::from(fold)
}

/// Validates that every bound composition has the expected column count and in-bounds indices.
pub fn validate_compositions(compositions: &[BoundComposition], n_cols: usize) {
	for bound in compositions {
		assert_eq!(
			bound.cols.len(),
			bound.composition.n_in(),
			"composition {:?} expects {} columns, got {}",
			bound.composition,
			bound.composition.n_in(),
			bound.cols.len()
		);
		for &col in &bound.cols {
			assert!(col < n_cols, "column index {col} out of bounds for {n_cols} columns");
		}
	}
}

/// Sums each bound composition's round evaluations over the pairs of the given (already folded)
/// columns, eq-weighted if given.
pub fn pair_map_reduce<F: Field>(
	cols: &[&[F]],
	eq_point: Option<&[F]>,
	compositions: &[BoundComposition],
) -> Vec<Vec<F>> {
	validate_compositions(compositions, cols.len());
	let log_lens: Vec<usize> = cols.iter().map(|c| c.len().ilog2() as usize).collect();
	let log_n = round_log_len(&log_lens, false);
	let half = 1 << (log_n - 1);
	let eq = eq_point.map(|p| {
		assert_eq!(p.len() + 1, log_n, "eq_point must have n - 1 coordinates");
		eq_ind_partial_eval_scalars(p)
	});

	compositions
		.iter()
		.map(|bound| match bound.composition.degree() {
			1 => {
				let c0 = cols[bound.cols[0]];
				let y1 = (0..half)
					.map(|i| {
						let w = eq.as_deref().map_or(F::ONE, |e| e[i]);
						w * c0[i + half]
					})
					.sum();
				vec![y1]
			}
			2 => {
				let mut hi_vals = vec![F::ZERO; bound.cols.len()];
				let mut dir_vals = vec![F::ZERO; bound.cols.len()];
				let (mut y1, mut y_inf) = (F::ZERO, F::ZERO);
				for i in 0..half {
					for (slot, &c) in bound.cols.iter().enumerate() {
						let lo = cols[c][i];
						let hi = cols[c][i + half];
						hi_vals[slot] = hi;
						dir_vals[slot] = lo + hi;
					}
					let w = eq.as_deref().map_or(F::ONE, |e| e[i]);
					y1 += w * bound.composition.eval(&hi_vals);
					y_inf += w * bound.composition.eval_infinity(&dir_vals);
				}
				vec![y1, y_inf]
			}
			d => unreachable!("supported compositions have degree 1 or 2, got {d}"),
		})
		.collect()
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

/// Binds the highest variable of a borrowed slice `s` to `r`.
fn fold_borrowed<F: Field>(s: &[F], r: F) -> Vec<F> {
	let half = s.len() / 2;
	iter::zip(&s[..half], &s[half..])
		.map(|(&lo, &hi)| extrapolate_line(lo, hi, r))
		.collect()
}

/// Binds the highest variable of `col`, returning a half-size owned buffer.
fn fold_col_owned<F: BinaryField>(col: Column<Vec<F>, &[F]>, r: F) -> Vec<F> {
	match col {
		Column::Owned(mut v) => {
			fold_highest_var(&mut v, r);
			v
		}
		Column::Borrowed(s) => fold_borrowed(s, r),
	}
}

/// Binds the highest variable of `col` in place; a borrowed column becomes a fresh owned one.
fn fold_col<F: BinaryField>(col: &mut Column<Vec<F>, &[F]>, r: F) {
	match col {
		Column::Owned(v) => fold_highest_var(v, r),
		Column::Borrowed(s) => *col = Column::Owned(fold_borrowed(s, r)),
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

	fn tensor_expand<'a>(&self, point: &'a [F]) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		Box::new(move || eq_ind_partial_eval_scalars(point))
	}

	fn inner_product<'a>(&self, a: &'a [F], b: &'a [F]) -> Lazy<'a, F>
	where
		Self: 'a,
	{
		Box::new(move || inner_product(a.iter().copied(), b.iter().copied()))
	}

	fn evaluate_multilinear<'a>(&self, mle: &'a [F], point: &'a [F]) -> Lazy<'a, F>
	where
		Self: 'a,
	{
		Box::new(move || evaluate_inplace_scalars(mle.to_vec(), point))
	}

	fn fold_words<'a>(&self, words: &'a [Word], weights: &[F; Word::BITS]) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		let weights = *weights;
		Box::new(move || fold_words(words, &weights))
	}

	fn fold_words_batch<'a>(
		&self,
		words: &[&'a [Word]],
		weights: &[F; Word::BITS],
	) -> Lazy<'a, Vec<Vec<F>>>
	where
		Self: 'a,
	{
		let words = words.to_vec();
		let weights = *weights;
		Box::new(move || {
			words
				.into_iter()
				.map(|slice| fold_words(slice, &weights))
				.collect()
		})
	}

	fn fold_highest_var<'a>(&self, col: Column<Vec<F>, &'a [F]>, r: F) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		Box::new(move || fold_col_owned(col, r))
	}

	fn fold_pair_map_reduce<'a, 's: 'a>(
		&self,
		cols: &'a mut [Column<Vec<F>, &'s [F]>],
		r: Option<F>,
		eq_point: Option<&'a [F]>,
		compositions: &'a [BoundComposition],
	) -> Lazy<'a, Vec<Vec<F>>>
	where
		Self: 'a,
	{
		Box::new(move || {
			validate_compositions(compositions, cols.len());
			let log_lens: Vec<usize> = cols
				.iter()
				.map(|c| view(c).len().ilog2() as usize)
				.collect();
			let log_n = round_log_len(&log_lens, r.is_some());
			if let Some(p) = eq_point {
				assert_eq!(p.len() + 1, log_n, "eq_point must have n - 1 coordinates");
			}
			if let Some(r) = r {
				cols.iter_mut().for_each(|col| fold_col(col, r));
			}
			let views: Vec<&[F]> = cols.iter().map(|c| view(c)).collect();
			pair_map_reduce(&views, eq_point, compositions)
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

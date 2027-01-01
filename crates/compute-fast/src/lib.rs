// Copyright 2026-2027 The Binius Developers

//! Packed-field SIMD and Rayon CPU backend for [`binius_compute::Compute`].
//!
//! # When to use this crate
//!
//! Use [`FastCompute`] as the high-throughput CPU implementation of [`binius_compute::Compute`]
//! over any [`PackedField`] type (such as `OptimalPackedB128`).
//!
//! # Key types
//!
//! - [`FastCompute`]: multi-threaded packed-field backend over [`FieldVec`] and Rayon,
//!   parameterized by an [`Allocator`] (defaulting to [`GlobalAllocator`], or
//!   [`&BufferPool`](BufferPool) to recycle working buffers).
//! - [`BitAxisFolder`]: reusable Method-of-Four-Russians bit-axis word folder backing
//!   [`Compute::fold_words`] and fused BitAnd operand folding.
//!
//! # Related crates
//!
//! - `binius-alloc`: [`Allocator`], [`BufferPool`], and [`GlobalAllocator`].
//! - `binius-compute`: the [`Compute`] trait and `ReferenceCompute`.
//! - `binius-ip-prover`: `Compute`-backed sumcheck and MLE-check provers.
//! - `binius-math`: packed field buffers and multilinear operations.

#![warn(rustdoc::missing_crate_level_docs)]

mod bit_axis;
#[cfg(test)]
mod tests;

use std::{array, iter, marker::PhantomData};

#[cfg(doc)]
use binius_alloc::BufferPool;
use binius_alloc::{Allocator, GlobalAllocator, VecLike};
use binius_compute::{BoundComposition, Column, Composition, Compute, Lazy, reference};
use binius_core::word::Word;
use binius_field::{BinaryField, PackedField, WideMul};
use binius_math::{
	FieldBuffer, FieldSlice, FieldVec,
	inner_product::inner_product_par,
	line::extrapolate_line,
	multilinear::{
		eq::eq_ind_partial_eval_in,
		evaluate::evaluate_in,
		fold::{fold_highest_var, fold_highest_var_inplace},
	},
};
use binius_utils::rayon::task_size::{IndexedParallelIteratorExt, min_len_for_bytes};
pub use bit_axis::BitAxisFolder;
use rayon::prelude::*;

/// Downloads a packed field slice into a flat host `Vec` of scalars.
///
/// Below the byte-budget floor this writes sequentially into spare capacity so small downloads
/// avoid Rayon handoff latency; above it, packed words unpack in parallel across workers.
fn to_host_slice<P: PackedField>(s: FieldSlice<'_, P>) -> Vec<P::Scalar> {
	let len = s.len();
	if s.log_len() < P::LOG_WIDTH {
		return s.iter_scalars().collect();
	}
	let mut out = Vec::with_capacity(len);
	let spare = &mut out.spare_capacity_mut()[..len];
	let packed = s.as_ref();
	if packed.len() <= min_len_for_bytes::<[P; 2]>() {
		for (dst, word) in iter::zip(spare.chunks_exact_mut(P::WIDTH), packed) {
			for (slot, scalar) in iter::zip(dst, word.iter()) {
				slot.write(scalar);
			}
		}
	} else {
		// Each packed word unpacks into `P::WIDTH` scalar slots, moving two packed words' worth of
		// memory traffic (one read, one write) per iteration.
		(spare.par_chunks_exact_mut(P::WIDTH), packed.par_iter())
			.into_par_iter()
			.with_min_task_bytes::<[P; 2]>()
			.for_each(|(dst, word)| {
				for (slot, scalar) in iter::zip(dst, word.iter()) {
					slot.write(scalar);
				}
			});
	}
	// SAFETY: `s.log_len() >= P::LOG_WIDTH`, so `len == packed.len() * P::WIDTH` and every slot in
	// `spare` was written exactly once.
	unsafe { out.set_len(len) };
	out
}

/// Multi-threaded packed-field SIMD backend using Rayon for parallelism, parameterized by an
/// [`Allocator`] `A` for all backend-owned buffers and scratch tensors.
///
/// The allocator is state rather than a per-call argument because [`Compute::FieldVec`] and
/// [`Compute::WordVec`] name the owned buffer types (`FieldVec<P, A>` and `A::Vec<Word>`), and
/// associated types cannot depend on a method's generic parameter.
///
/// # Implementation notes
///
/// - **Packed buffers:** `FieldVec` is [`FieldVec<P, A>`](FieldVec), `FieldSlice<'a>` is
///   [`FieldSlice<'a, P>`](FieldSlice), and `WordVec` is `A::Vec<Word>`. Pass
///   [`&BufferPool`](BufferPool) via [`FastCompute::with_allocator`] to recycle working buffers
///   instead of allocating on the global heap.
/// - **Parallel combinators:** [`Compute::join`] delegates to `rayon::join` and
///   [`Compute::join_all`] runs futures with Rayon parallel iterators.
/// - **Fused eq-weighted rounds:** For [`Compute::fold_pair_map_reduce`] with both `r` and
///   `eq_point` above packing width (`P::LOG_WIDTH`), the previous round's fold is fused directly
///   into each chunk read, only the low chunk equality-indicator coordinates are expanded, chunk
///   sums are combined across a Rayon bisection tree, and products are accumulated with [`WideMul`]
///   reduced once per chunk.
/// - **Monomorphized composition loops:** Each chunk dispatches once per [`Composition`] variant
///   into monomorphized inner loops.
/// - **Word folding:** [`Compute::fold_words`] and [`Compute::fold_words_batch`] delegate to
///   [`BitAxisFolder`], with `fold_words_batch` building the lookup tables once and sharing them
///   across all slices in parallel.
pub struct FastCompute<P, A: Allocator = GlobalAllocator> {
	alloc: A,
	_marker: PhantomData<fn() -> P>,
}

impl<P> FastCompute<P, GlobalAllocator> {
	/// Creates the backend using the global heap allocator.
	pub const fn new() -> Self {
		Self::with_allocator(GlobalAllocator)
	}
}

impl<P, A: Allocator> FastCompute<P, A> {
	/// Creates the backend whose buffers and scratch tensors are drawn from `alloc`.
	///
	/// Pass [`&BufferPool`](BufferPool) to recycle working buffers across the operations a prover
	/// runs.
	pub const fn with_allocator(alloc: A) -> Self {
		Self {
			alloc,
			_marker: PhantomData,
		}
	}

	/// Returns the underlying allocator by value.
	///
	/// Transitional escape hatch for passing the allocator to code that has not migrated onto
	/// [`Compute`] yet (such as Merkle tree construction or unmigrated buffer builders).
	pub const fn alloc(&self) -> A {
		self.alloc
	}

	/// Borrows the underlying allocator for the lifetime of `&self`.
	///
	/// Transitional escape hatch for unmigrated sub-provers that borrow `&'a A` rather than
	/// taking `A` by value.
	pub const fn alloc_ref(&self) -> &A {
		&self.alloc
	}
}

impl<P> Default for FastCompute<P, GlobalAllocator> {
	fn default() -> Self {
		Self::new()
	}
}

/// Binds the highest variable of `col`; a borrowed column becomes a fresh owned one.
fn fold_col<P: PackedField, A: Allocator>(
	alloc: &A,
	col: &mut Column<FieldVec<P, A>, FieldSlice<'_, P>>,
	r: P::Scalar,
) {
	match col {
		Column::Owned(v) => fold_highest_var_inplace(v, r),
		Column::Borrowed(s) => *col = Column::Owned(fold_highest_var(alloc, s, r)),
	}
}

/// Log2 of the scalars per chunk of the eq-weighted pass (64 KiB of columns at 128 bits).
const MAX_CHUNK_VARS: usize = 12;

fn total_slots(compositions: &[BoundComposition]) -> usize {
	compositions.iter().map(|c| c.composition.degree()).sum()
}

fn unflatten_evals<F: Copy>(compositions: &[BoundComposition], flat: &[F]) -> Vec<Vec<F>> {
	let mut iter = flat.iter().copied();
	compositions
		.iter()
		.map(|c| iter.by_ref().take(c.composition.degree()).collect())
		.collect()
}

/// Monomorphized eq-weighted inner loop for a single degree-1 column (`MultilinearEvalEvaluator`).
fn eval_identity_eq<P: PackedField>(hi: &[P], eq: &[P]) -> P {
	assert_eq!(hi.len(), eq.len());
	let mut y1 = <P as WideMul>::Output::default();
	for (&h, &eq_i) in iter::zip(hi, eq) {
		y1 += P::wide_mul(h, eq_i);
	}
	P::reduce(y1)
}

/// Monomorphized eq-weighted inner loop for an `N`-input quadratic composition
/// (`QuadraticMleEvaluator`).
fn eval_quadratic_eq<P: PackedField, const N: usize>(
	lo: &[&[P]],
	hi: &[&[P]],
	col_ids: [usize; N],
	eq: &[P],
	comp: impl Fn([P; N]) -> P,
	comp_inf: impl Fn([P; N]) -> P,
) -> [P; 2] {
	let los = col_ids.map(|c| lo[c]);
	let his = col_ids.map(|c| hi[c]);
	let mut y1 = <P as WideMul>::Output::default();
	let mut y_inf = <P as WideMul>::Output::default();
	for (j, &eq_i) in eq.iter().enumerate() {
		let evals_1 = array::from_fn(|i| his[i][j]);
		let evals_inf = array::from_fn(|i| los[i][j] + his[i][j]);
		y1 += P::wide_mul(comp(evals_1), eq_i);
		y_inf += P::wide_mul(comp_inf(evals_inf), eq_i);
	}
	[P::reduce(y1), P::reduce(y_inf)]
}

/// Monomorphized unweighted inner loop for an `N`-input quadratic composition.
fn eval_quadratic_unweighted<P: PackedField, const N: usize>(
	lo: &[&[P]],
	hi: &[&[P]],
	col_ids: [usize; N],
	len: usize,
	comp: impl Fn([P; N]) -> P,
	comp_inf: impl Fn([P; N]) -> P,
) -> [P; 2] {
	let los = col_ids.map(|c| lo[c]);
	let his = col_ids.map(|c| hi[c]);
	let (mut y1, mut y_inf) = (P::zero(), P::zero());
	for j in 0..len {
		let evals_1 = array::from_fn(|i| his[i][j]);
		let evals_inf = array::from_fn(|i| los[i][j] + his[i][j]);
		y1 += comp(evals_1);
		y_inf += comp_inf(evals_inf);
	}
	[y1, y_inf]
}

/// The eq-weighted sum of `compositions` over one chunk, dispatched per `Composition` variant so
/// each hot loop stays monomorphized and register-allocated with `WideMul` accumulation.
fn chunk_map_eq<P: PackedField>(
	compositions: &[BoundComposition],
	eq: &[P],
	lo: &[&[P]],
	hi: &[&[P]],
) -> Vec<P> {
	let mut out = Vec::with_capacity(total_slots(compositions));
	for bound in compositions {
		match bound.composition {
			Composition::Identity => {
				out.push(eval_identity_eq(hi[bound.cols[0]], eq));
			}
			Composition::BivariateProduct => {
				let cols: [usize; 2] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_eq(lo, hi, cols, eq, |[a, b]| a * b, |[a, b]| a * b));
			}
			Composition::MulConstraint => {
				let cols: [usize; 3] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_eq(
					lo,
					hi,
					cols,
					eq,
					|[a, b, c]| a * b - c,
					|[a, b, _]| a * b,
				));
			}
			Composition::FracAddNumerator => {
				let cols: [usize; 4] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_eq(
					lo,
					hi,
					cols,
					eq,
					|[n0, n1, d0, d1]| n0 * d1 + n1 * d0,
					|[n0, n1, d0, d1]| n0 * d1 + n1 * d0,
				));
			}
		}
	}
	out
}

/// The unweighted sum of `compositions` over one packed slice chunk of length `len`.
fn chunk_map_unweighted<P: PackedField>(
	compositions: &[BoundComposition],
	len: usize,
	lo: &[&[P]],
	hi: &[&[P]],
) -> Vec<P> {
	let mut out = Vec::with_capacity(total_slots(compositions));
	for bound in compositions {
		match bound.composition {
			Composition::Identity => {
				out.push(hi[bound.cols[0]][..len].iter().copied().sum());
			}
			Composition::BivariateProduct => {
				let cols: [usize; 2] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_unweighted(
					lo,
					hi,
					cols,
					len,
					|[a, b]| a * b,
					|[a, b]| a * b,
				));
			}
			Composition::MulConstraint => {
				let cols: [usize; 3] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_unweighted(
					lo,
					hi,
					cols,
					len,
					|[a, b, c]| a * b - c,
					|[a, b, _]| a * b,
				));
			}
			Composition::FracAddNumerator => {
				let cols: [usize; 4] = bound
					.cols
					.as_slice()
					.try_into()
					.expect("validated composition arity");
				out.extend(eval_quadratic_unweighted(
					lo,
					hi,
					cols,
					len,
					|[n0, n1, d0, d1]| n0 * d1 + n1 * d0,
					|[n0, n1, d0, d1]| n0 * d1 + n1 * d0,
				));
			}
		}
	}
	out
}

/// Sums `compositions` over the pairs of `cols`, packed when a half spans at least one packed
/// element.
///
/// Without eq the sums are plain `P` sums. With `eq_point`, like `SharedMleCheckProver::execute`:
/// only the eq tensor over the low `chunk_vars` coordinates is built. Each chunk accumulates
/// `wide_mul(comp_out, eq)` unreduced and reduces once; the remaining (suffix) coordinates are
/// folded in while combining chunk results, `lo + z * (hi - lo)`.
fn pair_map_reduce<P: PackedField<Scalar: BinaryField>, A: Allocator>(
	alloc: &A,
	cols: &[FieldSlice<'_, P>],
	eq_point: Option<&[P::Scalar]>,
	compositions: &[BoundComposition],
) -> Vec<Vec<P::Scalar>> {
	reference::validate_compositions(compositions, cols.len());
	let log_lens: Vec<usize> = cols.iter().map(|c| c.log_len()).collect();
	let log_n = reference::round_log_len(&log_lens, false);
	if let Some(p) = eq_point {
		assert_eq!(p.len() + 1, log_n, "eq_point must have n - 1 coordinates");
	}
	if log_n - 1 < P::LOG_WIDTH {
		let scalars: Vec<Vec<P::Scalar>> =
			cols.iter().map(|c| c.iter_scalars().collect()).collect();
		let views: Vec<&[P::Scalar]> = scalars.iter().map(Vec::as_slice).collect();
		return reference::pair_map_reduce(&views, eq_point, compositions);
	}
	// Lengths in packed elements. Bind the halves once, outside the element loop.
	let n = 1 << (log_n - P::LOG_WIDTH);
	let los: Vec<&[P]> = cols.iter().map(|c| &c.as_ref()[..n / 2]).collect();
	let his: Vec<&[P]> = cols.iter().map(|c| &c.as_ref()[n / 2..]).collect();
	let n_slots = total_slots(compositions);

	let sums = eq_point.map_or_else(
		|| {
			// shortcut: plain P sums, no wide accumulation; the weighted path is the hot one.
			const CHUNK: usize = 256;
			(0..(n / 2).div_ceil(CHUNK))
				.into_par_iter()
				.map(|k| {
					let range = k * CHUNK..((k + 1) * CHUNK).min(n / 2);
					let len = range.len();
					let lo: Vec<&[P]> = los.iter().map(|c| &c[range.clone()]).collect();
					let hi: Vec<&[P]> = his.iter().map(|c| &c[range.clone()]).collect();
					chunk_map_unweighted(compositions, len, &lo, &hi)
				})
				.reduce(
					|| vec![P::zero(); n_slots],
					|mut a, b| {
						a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
						a
					},
				)
		},
		|p| {
			let chunk_vars = (log_n - 1).min(MAX_CHUNK_VARS.max(P::LOG_WIDTH));
			let eq_chunk = eq_ind_partial_eval_in::<A, P>(alloc, &p[..chunk_vars]);
			// Bind a shared slice before entering the parallel closure because `A::Vec<P>` is not
			// `Sync`.
			let eq_slice = eq_chunk.as_ref();
			let chunk_len = 1 << (chunk_vars - P::LOG_WIDTH);
			let map = |k: usize| {
				let range = k * chunk_len..(k + 1) * chunk_len;
				let lo: Vec<&[P]> = los.iter().map(|c| &c[range.clone()]).collect();
				let hi: Vec<&[P]> = his.iter().map(|c| &c[range.clone()]).collect();
				chunk_map_eq(compositions, eq_slice, &lo, &hi)
			};
			reduce_tree(0, log_n - 1 - chunk_vars, chunk_vars, p, &split_chunks, &map)
		},
	);
	let flat: Vec<P::Scalar> = sums.iter().map(|p| p.iter().sum()).collect();
	unflatten_evals(compositions, &flat)
}

/// Splits chunks `first..first + 2^depth` in two.
const fn split_chunks(first: usize, depth: usize) -> [usize; 2] {
	[first, first + (1 << (depth - 1))]
}

/// Maps the `2^depth` chunks of `state` and combines them, folding eq coordinate
/// `p[chunk_vars + depth - 1]` at each level of the bisection.
fn reduce_tree<P: PackedField, S: Send>(
	state: S,
	depth: usize,
	chunk_vars: usize,
	p: &[P::Scalar],
	split: &(impl Fn(S, usize) -> [S; 2] + Sync),
	map: &(impl Fn(S) -> Vec<P> + Sync),
) -> Vec<P> {
	if depth == 0 {
		return map(state);
	}
	let [a, b] = split(state, depth);
	let (mut lhs, rhs) = rayon::join(
		|| reduce_tree(a, depth - 1, chunk_vars, p, split, map),
		|| reduce_tree(b, depth - 1, chunk_vars, p, split, map),
	);
	let z = P::broadcast(p[chunk_vars + depth - 1]);
	for (lo, hi) in lhs.iter_mut().zip(rhs) {
		*lo += z * (hi - *lo);
	}
	lhs
}

/// One half (`lo` or `hi`) of a column's folded output, deferred: `a` and `b` are the old column's
/// matching segments on the highest variable. In place overwrites `a`; out of place fills `dst`.
enum Seg<'a, P> {
	InPlace {
		a: &'a mut [P],
		b: &'a [P],
	},
	OutOfPlace {
		dst: &'a mut [P],
		a: &'a [P],
		b: &'a [P],
	},
}

impl<'a, P: PackedField> Seg<'a, P> {
	const fn split_half(self) -> [Self; 2] {
		match self {
			Self::InPlace { a, b } => {
				let (a0, a1) = a.split_at_mut(a.len() / 2);
				let (b0, b1) = b.split_at(b.len() / 2);
				[
					Self::InPlace { a: a0, b: b0 },
					Self::InPlace { a: a1, b: b1 },
				]
			}
			Self::OutOfPlace { dst, a, b } => {
				let (d0, d1) = dst.split_at_mut(dst.len() / 2);
				let (a0, a1) = a.split_at(a.len() / 2);
				let (b0, b1) = b.split_at(b.len() / 2);
				[
					Self::OutOfPlace {
						dst: d0,
						a: a0,
						b: b0,
					},
					Self::OutOfPlace {
						dst: d1,
						a: a1,
						b: b1,
					},
				]
			}
		}
	}

	/// Writes `a + r * (b - a)` and returns it.
	fn fold(self, r: P) -> &'a [P] {
		match self {
			Self::InPlace { a, b } => {
				for (x, &y) in a.iter_mut().zip(b) {
					*x = extrapolate_line(*x, y, r);
				}
				a
			}
			Self::OutOfPlace { dst, a, b } => {
				for (d, (&x, &y)) in dst.iter_mut().zip(a.iter().zip(b)) {
					*d = extrapolate_line(x, y, r);
				}
				dst
			}
		}
	}
}

/// Bisects every column's `[lo, hi]` pair on its highest remaining variable.
fn split_cols<P: PackedField>(
	cols: Vec<[Seg<'_, P>; 2]>,
	_depth: usize,
) -> [Vec<[Seg<'_, P>; 2]>; 2] {
	let (c0, c1) = cols
		.into_iter()
		.map(|[lo, hi]| {
			let ([lo0, lo1], [hi0, hi1]) = (lo.split_half(), hi.split_half());
			([lo0, hi0], [lo1, hi1])
		})
		.unzip();
	[c0, c1]
}

/// `pair_map_reduce` of the columns folded by `r`, with the fold fused into the map's read, like
/// `MleStore::map_reduce_with_fold`. Owned columns fold in place and truncate; borrowed ones fold
/// into a fresh buffer and become owned. Needs `chunk_vars >= P::LOG_WIDTH` (the caller checks).
fn fold_pair_map_reduce_fused<P: PackedField<Scalar: BinaryField>, A: Allocator>(
	alloc: &A,
	cols: &mut [Column<FieldVec<P, A>, FieldSlice<'_, P>>],
	r: P::Scalar,
	p: &[P::Scalar],
	compositions: &[BoundComposition],
) -> Vec<Vec<P::Scalar>> {
	reference::validate_compositions(compositions, cols.len());
	let n = p.len(); // folded log_len minus one: the variable the chunks and tree split
	let half = 1 << (n + 1 - P::LOG_WIDTH); // old column = [a, b], `half` packed elements each
	let mut dsts: Vec<Option<FieldVec<P, A>>> = cols
		.iter()
		.map(|c| matches!(c, Column::Borrowed(_)).then(|| FieldBuffer::zeros_in(alloc, n + 1)))
		.collect();
	let segs: Vec<[Seg<'_, P>; 2]> = cols
		.iter_mut()
		.zip(&mut dsts)
		.map(|(col, dst)| match (col, dst) {
			(Column::Owned(v), _) => {
				let (a, b) = v.as_mut().split_at_mut(half);
				let (a0, a1) = a.split_at_mut(half / 2);
				let (b0, b1) = b.split_at(half / 2);
				[Seg::InPlace { a: a0, b: b0 }, Seg::InPlace { a: a1, b: b1 }]
			}
			(Column::Borrowed(s), Some(dst)) => {
				let s: &FieldSlice<'_, P> = s;
				let (a, b) = s.as_ref().split_at(half);
				let (d0, d1) = dst.as_mut().split_at_mut(half / 2);
				let (a0, a1) = a.split_at(half / 2);
				let (b0, b1) = b.split_at(half / 2);
				[
					Seg::OutOfPlace {
						dst: d0,
						a: a0,
						b: b0,
					},
					Seg::OutOfPlace {
						dst: d1,
						a: a1,
						b: b1,
					},
				]
			}
			(Column::Borrowed(_), None) => unreachable!(),
		})
		.collect();

	let chunk_vars = n.min(MAX_CHUNK_VARS.max(P::LOG_WIDTH));
	let eq_chunk = eq_ind_partial_eval_in::<A, P>(alloc, &p[..chunk_vars]);
	// Bind a shared slice before entering the parallel closure because `A::Vec<P>` is not `Sync`.
	let eq_slice = eq_chunk.as_ref();
	let r = P::broadcast(r);
	let map = |cols: Vec<[Seg<'_, P>; 2]>| {
		let (lo, hi): (Vec<_>, Vec<_>) = cols
			.into_iter()
			.map(|[l, h]| (l.fold(r), h.fold(r)))
			.unzip();
		chunk_map_eq(compositions, eq_slice, &lo, &hi)
	};
	let sums = reduce_tree(segs, n - chunk_vars, chunk_vars, p, &split_cols, &map);

	for (col, dst) in cols.iter_mut().zip(dsts) {
		match (col, dst) {
			(Column::Owned(v), _) => v.truncate(n + 1),
			(col, dst) => *col = Column::Owned(dst.expect("borrowed columns get a destination")),
		}
	}
	let flat: Vec<P::Scalar> = sums.iter().map(|p| p.iter().sum()).collect();
	unflatten_evals(compositions, &flat)
}

impl<P: PackedField<Scalar: BinaryField>, A: Allocator> Compute<P::Scalar> for FastCompute<P, A> {
	type FieldVec = FieldVec<P, A>;
	type FieldSlice<'a> = FieldSlice<'a, P>;
	type WordVec = A::Vec<Word>;
	type WordSlice<'a> = &'a [Word];
	type Future<'a, T: Send + 'a> = Lazy<'a, T>;

	fn copy_field_from_host(&self, values: &[P::Scalar]) -> FieldVec<P, A> {
		FieldBuffer::from_values_in(&self.alloc, values)
	}

	fn copy_words_from_host(&self, words: &[Word]) -> A::Vec<Word> {
		let mut buf = self.alloc.alloc(words.len());
		buf.extend_from_slice(words);
		buf
	}

	fn as_slice<'a>(&self, v: &'a FieldVec<P, A>) -> FieldSlice<'a, P> {
		v.as_view()
	}

	fn as_word_slice<'a>(&self, v: &'a A::Vec<Word>) -> &'a [Word] {
		v
	}

	fn to_host<'a>(&self, v: Column<FieldVec<P, A>, FieldSlice<'a, P>>) -> Lazy<'a, Vec<P::Scalar>>
	where
		Self: 'a,
	{
		Box::new(move || match v {
			Column::Owned(v) => to_host_slice(v.as_view()),
			Column::Borrowed(s) => to_host_slice(s),
		})
	}

	fn tensor_expand<'a>(&self, point: &'a [P::Scalar]) -> Lazy<'a, FieldVec<P, A>>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		Box::new(move || eq_ind_partial_eval_in(&alloc, point))
	}

	fn inner_product<'a>(&self, a: FieldSlice<'a, P>, b: FieldSlice<'a, P>) -> Lazy<'a, P::Scalar>
	where
		Self: 'a,
	{
		Box::new(move || inner_product_par(&a, &b))
	}

	fn evaluate_multilinear<'a>(
		&self,
		mle: FieldSlice<'a, P>,
		point: &'a [P::Scalar],
	) -> Lazy<'a, P::Scalar>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		Box::new(move || evaluate_in(&alloc, &mle, point))
	}

	fn fold_words<'a>(
		&self,
		words: &'a [Word],
		weights: &[P::Scalar; Word::BITS],
	) -> Lazy<'a, FieldVec<P, A>>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		let weights = *weights;
		Box::new(move || BitAxisFolder::new(&weights).fold::<P, A>(&alloc, words))
	}

	fn fold_words_batch<'a>(
		&self,
		words: &[&'a [Word]],
		weights: &[P::Scalar; Word::BITS],
	) -> Lazy<'a, Vec<FieldVec<P, A>>>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		let words = words.to_vec();
		let weights = *weights;
		Box::new(move || {
			if words.is_empty() {
				return Vec::new();
			}
			let folder = BitAxisFolder::new(&weights);
			words
				.into_par_iter()
				.map(|slice| folder.fold::<P, A>(&alloc, slice))
				.collect()
		})
	}

	fn fold_highest_var<'a>(
		&self,
		col: Column<FieldVec<P, A>, FieldSlice<'a, P>>,
		r: P::Scalar,
	) -> Lazy<'a, FieldVec<P, A>>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		Box::new(move || match col {
			Column::Owned(mut v) => {
				fold_highest_var_inplace(&mut v, r);
				v
			}
			Column::Borrowed(s) => fold_highest_var(&alloc, &s, r),
		})
	}

	fn fold_pair_map_reduce<'a, 's: 'a>(
		&self,
		cols: &'a mut [Column<FieldVec<P, A>, FieldSlice<'s, P>>],
		r: Option<P::Scalar>,
		eq_point: Option<&'a [P::Scalar]>,
		compositions: &'a [BoundComposition],
	) -> Lazy<'a, Vec<Vec<P::Scalar>>>
	where
		Self: 'a,
	{
		let alloc = self.alloc;
		Box::new(move || {
			reference::validate_compositions(compositions, cols.len());
			let log_lens: Vec<usize> = cols
				.iter()
				.map(|c| match c {
					Column::Owned(v) => v.log_len(),
					Column::Borrowed(s) => s.log_len(),
				})
				.collect();
			let n = reference::round_log_len(&log_lens, r.is_some());
			if let Some(p) = eq_point {
				assert_eq!(p.len() + 1, n, "eq_point must have n - 1 coordinates");
			}
			// Below packing width the columns are cache-resident: fold, then map.
			if let (Some(r), Some(p)) = (r, eq_point)
				&& n > P::LOG_WIDTH
			{
				return fold_pair_map_reduce_fused(&alloc, cols, r, p, compositions);
			}
			if let Some(r) = r {
				cols.iter_mut().for_each(|col| fold_col(&alloc, col, r));
			}
			let views: Vec<_> = cols
				.iter()
				.map(|col| match col {
					Column::Owned(v) => v.as_view(),
					Column::Borrowed(s) => s.as_view(),
				})
				.collect();
			pair_map_reduce(&alloc, &views, eq_point, compositions)
		})
	}

	fn join<'a, T: Send + 'a, U: Send + 'a>(
		&self,
		a: Lazy<'a, T>,
		b: Lazy<'a, U>,
	) -> Lazy<'a, (T, U)> {
		Box::new(move || rayon::join(a, b))
	}

	fn join_all<'a, T: Send + 'a>(&self, futures: Vec<Lazy<'a, T>>) -> Lazy<'a, Vec<T>> {
		Box::new(move || futures.into_par_iter().map(|f| f()).collect())
	}

	fn then<'a, T: Send + 'a, U: Send + 'a>(
		&self,
		a: Lazy<'a, T>,
		f: impl FnOnce(T) -> Lazy<'a, U> + Send + 'a,
	) -> Lazy<'a, U> {
		Box::new(move || f(a())())
	}

	fn exec<'a, T: Send + 'a>(&self, f: Lazy<'a, T>) -> T {
		f()
	}
}

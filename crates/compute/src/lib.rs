// Copyright 2026 The Binius Developers

//! Lazy compute backend abstraction for Binius64 provers.
//!
//! This crate defines the [`Compute`] trait so prover control flow (sumcheck rounds, MLE-check
//! interpolation, Fiat-Shamir transcripts) can be written once over scalar field elements `F`,
//! while delegating buffer storage and heavy multilinear kernels to a backend that may own a
//! separate memory space (such as GPU device memory).
//!
//! # Execution model
//!
//! Operations on [`Compute`] return a lazy [`Compute::Future`] rather than executing eagerly.
//! Callers compose pipelines with three combinators and synchronize explicitly:
//!
//! - [`Compute::join`] / [`Compute::join_all`] compose independent futures that a backend may
//!   execute in parallel.
//! - [`Compute::then`] chains dependent work. Over buffer handles (`FieldVec`), a device backend
//!   can enqueue the continuation without synchronizing with the host; over a device-computed
//!   scalar (`F`), entering the host closure requires a device-to-host sync.
//! - [`Compute::exec`] runs the composed future and returns its result.
//!
//! Because futures borrow their input slices (`FieldSlice<'a>`, `WordSlice<'a>`) or column slices
//! (`&'a mut [Column<..>]`), Rust's borrow checker prevents host code from mutating or dropping a
//! buffer while a future referencing it is still in flight.
//!
//! # Memory model
//!
//! Prover code never observes packed SIMD types (`PackedField`) or raw pointers into backend
//! memory. Each backend defines opaque owned and borrowed buffer types:
//!
//! - `FieldVec` / `FieldSlice<'a>`: power-of-two length buffers of field elements `F`.
//! - `WordVec` / `WordSlice<'a>`: buffers of 64-bit `Word`s.
//! - [`Column`]: either [`Column::Owned`] (writable in place) or [`Column::Borrowed`] (read-only
//!   view). A borrowed column is read in place during the first round and replaced with a fresh
//!   half-size owned buffer on its first fold, avoiding an upfront copy.
//!
//! Uploads ([`Compute::copy_field_from_host`], [`Compute::copy_words_from_host`]) are eager.
//! Downloads ([`Compute::to_host`]) and single-column folds ([`Compute::fold_highest_var`])
//! consume a [`Column`] by value so a fold can pipe directly into a download inside one
//! [`Compute::exec`].
//!
//! # Sumcheck and MLE-check rounds
//!
//! [`Compute::fold_pair_map_reduce`] optionally folds all columns by the previous round's
//! challenge `r` and evaluates a slice of [`BoundComposition`]s over every pair
//! `(col[i], col[i + 2^(n-1)])` in a shared map pass, optionally weighted by `eq(eq_point, i)`.
//! Whether the fold is physically fused into the map pass is up to the backend.
//!
//! Compositions use a closed [`Composition`] enum paired with column indices in
//! [`BoundComposition`], letting custom CPU and GPU backends dispatch directly to precompiled,
//! monomorphized kernels without runtime expression tracing or trait objects. Each composition
//! returns its sampled round evaluations (`[R(1)]` for degree 1, `[R(1), R(inf)]` for degree 2),
//! which the host interpolates with [`binius_ip_prover::sumcheck::round_evals::RoundEvals`].
//!
//! # Backends and drivers
//!
//! - [`ReferenceCompute`]: single-threaded scalar backend over `Vec<F>` with no direct Rayon
//!   dependency; other backend crates import its scalar helpers from [`mod@reference`].
//! - [`sumcheck::prove`]: generic plain sumcheck driver.
//! - [`mlecheck::ComputeMleCheckProver`]: implements `MleCheckProver<F>` over any [`Compute`]
//!   backend, compatible with `binius-ip-prover` batching and decorators.
//!
//! # Related crates
//!
//! - `binius-compute-fast`: packed-field SIMD and Rayon CPU backend (`FastCompute`) and operation
//!   benchmarks.
//! - `binius-math`: multilinear helpers and packed field buffers.
//! - `binius-ip` / `binius-ip-prover`: interactive polynomial protocol verifiers and CPU provers.

#![warn(rustdoc::missing_crate_level_docs)]

// Kept internal as a reference simulated-device backend to validate device-memory API
// compatibility.
#[allow(dead_code)]
mod fake;
pub mod mlecheck;
pub mod reference;
pub mod sumcheck;
#[cfg(test)]
mod tests;

use binius_core::word::Word;
use binius_field::{BinaryField, FieldOps};
pub use reference::ReferenceCompute;

/// The fixed set of multivariate compositions used by Binius64 sumchecks.
///
/// Keeping this a closed enum rather than an open trait lets GPU and device backends dispatch
/// directly to precompiled kernels without runtime expression tracing. Equality-indicator
/// weighting is handled separately via the `eq_point` argument of
/// [`Compute::fold_pair_map_reduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Composition {
	/// `x` (1 input, degree 1; multilinear evaluation claim).
	Identity,
	/// `a * b` (2 inputs, degree 2; prodcheck, shift, logUp*, fracadd denominator).
	BivariateProduct,
	/// `a * b - c` (3 inputs, degree 2; bitand, binmul, intmul, Spartan mulcheck).
	MulConstraint,
	/// `a * d + b * c` (4 inputs, degree 2; fractional-addition numerator).
	FracAddNumerator,
}

impl Composition {
	/// Number of input columns.
	pub const fn n_in(self) -> usize {
		match self {
			Self::Identity => 1,
			Self::BivariateProduct => 2,
			Self::MulConstraint => 3,
			Self::FracAddNumerator => 4,
		}
	}

	/// Degree of the composition along a line, i.e. in one folded variable.
	pub const fn degree(self) -> usize {
		match self {
			Self::Identity => 1,
			Self::BivariateProduct | Self::MulConstraint | Self::FracAddNumerator => 2,
		}
	}

	/// Evaluates on one element per column.
	pub fn eval<T: FieldOps>(self, x: &[T]) -> T {
		match self {
			Self::Identity => x[0].clone(),
			Self::BivariateProduct => x[0].clone() * &x[1],
			Self::MulConstraint => x[0].clone() * &x[1] - &x[2],
			Self::FracAddNumerator => x[0].clone() * &x[3] + x[1].clone() * &x[2],
		}
	}

	/// The homogeneous part of degree `self.degree()` (e.g. `a * b` for `a * b - c`): the leading
	/// coefficient of the composition along a line with direction `x`.
	pub fn eval_infinity<T: FieldOps>(self, x: &[T]) -> T {
		match self {
			Self::Identity => x[0].clone(),
			Self::BivariateProduct => x[0].clone() * &x[1],
			Self::MulConstraint => x[0].clone() * &x[1],
			Self::FracAddNumerator => x[0].clone() * &x[3] + x[1].clone() * &x[2],
		}
	}
}

/// One [`Composition`] bound to input column indices of a [`Compute::fold_pair_map_reduce`] pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundComposition {
	/// The multivariate polynomial applied to the selected columns.
	pub composition: Composition,
	/// Indices into the `cols` slice passed to [`Compute::fold_pair_map_reduce`].
	pub cols: Vec<usize>,
}

impl BoundComposition {
	/// Binds `composition` to the column indices `cols`.
	///
	/// # Panics
	///
	/// Panics if `cols.len() != composition.n_in()`.
	pub fn new(composition: Composition, cols: impl Into<Vec<usize>>) -> Self {
		let cols = cols.into();
		assert_eq!(cols.len(), composition.n_in());
		Self { composition, cols }
	}

	/// Multilinear evaluation (`x`) on column `col`.
	pub fn identity(col: usize) -> Self {
		Self::new(Composition::Identity, [col])
	}

	/// Bivariate product (`a * b`) on columns `[a, b]`.
	pub fn bivariate_product(cols: [usize; 2]) -> Self {
		Self::new(Composition::BivariateProduct, cols)
	}

	/// Multiplication / AND constraint (`a * b - c`) on columns `[a, b, c]`.
	pub fn mul_constraint(cols: [usize; 3]) -> Self {
		Self::new(Composition::MulConstraint, cols)
	}

	/// Fractional-addition numerator (`n0 * d1 + n1 * d0`) on columns `[n0, n1, d0, d1]`.
	pub fn frac_add_numerator(cols: [usize; 4]) -> Self {
		Self::new(Composition::FracAddNumerator, cols)
	}
}

/// A column of a sumcheck: owned by the caller, or borrowed read-only until its first fold.
///
/// A borrowed column is read in place; its first fold writes a fresh half-size [`Column::Owned`]
/// buffer instead of copying the column up front.
pub enum Column<V, S> {
	/// A buffer the backend may overwrite.
	Owned(V),
	/// A read-only view of the caller's buffer.
	Borrowed(S),
}

/// The future type every backend in this crate uses: a boxed closure run by `exec`.
pub type Lazy<'a, T> = Box<dyn FnOnce() -> T + Send + 'a>;

/// A compute backend. Ops build futures; nothing runs until [`Compute::exec`].
///
/// The trait is generic over the field (not an associated type) so a backend can implement it for
/// several fields, e.g. a SIMD backend per packed type.
///
/// Columns are owned by the host and borrowed by futures: read-only ops take a `FieldSlice<'a>`,
/// consuming single-column ops take `Column<FieldVec, FieldSlice<'a>>`, and round ops take
/// `&'a mut [Column<..>]`, so they can fold a lent column into a fresh buffer.
pub trait Compute<F: BinaryField>: Sync {
	/// An owned buffer of `2^log_len` field elements.
	type FieldVec: Send;
	/// A borrowed view of a field buffer.
	type FieldSlice<'a>: Copy + Send + 'a;
	/// An owned buffer of words.
	type WordVec: Send;
	/// A borrowed view of a word buffer.
	type WordSlice<'a>: Copy + Send + 'a;
	/// A description of work yielding `T`. Runs only in [`Compute::exec`].
	type Future<'a, T: Send + 'a>: Send + 'a;

	/// Uploads `values`, whose length is a power of two. Eager: uploads are not pipelined.
	fn copy_field_from_host(&self, values: &[F]) -> Self::FieldVec;
	/// Uploads `words`. Eager.
	fn copy_words_from_host(&self, words: &[Word]) -> Self::WordVec;
	/// Borrows a field buffer.
	fn as_slice<'a>(&self, v: &'a Self::FieldVec) -> Self::FieldSlice<'a>;
	/// Borrows a word buffer.
	fn as_word_slice<'a>(&self, v: &'a Self::WordVec) -> Self::WordSlice<'a>;

	/// Downloads a column to the host. The only way host code can observe field data.
	fn to_host<'a>(
		&self,
		v: Column<Self::FieldVec, Self::FieldSlice<'a>>,
	) -> Self::Future<'a, Vec<F>>
	where
		Self: 'a;
	/// The equality-indicator tensor of `point` (`eq_ind_partial_eval`).
	fn tensor_expand<'a>(&self, point: &'a [F]) -> Self::Future<'a, Self::FieldVec>;
	/// Sum of pointwise products.
	fn inner_product<'a>(
		&self,
		a: Self::FieldSlice<'a>,
		b: Self::FieldSlice<'a>,
	) -> Self::Future<'a, F>
	where
		Self: 'a;
	/// Evaluates the multilinear `mle` at `point`.
	///
	/// A required op rather than `tensor_expand` + `inner_product` via `then`: `inner_product`
	/// takes slices, and the tensor is owned by the `then` closure, so no slice of it outlives the
	/// closure.
	fn evaluate_multilinear<'a>(
		&self,
		mle: Self::FieldSlice<'a>,
		point: &'a [F],
	) -> Self::Future<'a, F>;
	/// `out[i] = sum_b bit_b(words[i]) * weights[b]`, zero-padded to a power of two.
	fn fold_words<'a>(
		&self,
		words: Self::WordSlice<'a>,
		weights: &[F; Word::BITS],
	) -> Self::Future<'a, Self::FieldVec>
	where
		Self: 'a;
	/// Binds the highest variable of `col` to `r`, returning the half-size owned buffer.
	fn fold_highest_var<'a>(
		&self,
		col: Column<Self::FieldVec, Self::FieldSlice<'a>>,
		r: F,
	) -> Self::Future<'a, Self::FieldVec>
	where
		Self: 'a;
	/// One sumcheck round in one op: folds the columns by `r` (if `Some`), then, for every
	/// `i < 2^(n-1)`, evaluates each bound composition on the pair `(col[i], col[i + 2^(n-1)])`
	/// at `X = 1` (and `X = infinity` for degree-2 compositions) and sums the outputs. Returns one
	/// `Vec<F>` of `comp.degree()` evaluations per composition in order. A [`Column::Borrowed`] is
	/// read in place and replaced by its folded copy.
	///
	/// All columns must have the same `log_len` (else this panics); `n` is that length after the
	/// fold. With `eq_point = Some(p)` (`p.len() == n - 1`) each pair's outputs are weighted by
	/// `eq(p, i)`, where bit `k` of `i` pairs with `p[k]`. How eq is realized is up to the backend:
	/// SIMD never materializes the full tensor.
	fn fold_pair_map_reduce<'a, 's: 'a>(
		&self,
		cols: &'a mut [Column<Self::FieldVec, Self::FieldSlice<'s>>],
		r: Option<F>,
		eq_point: Option<&'a [F]>,
		compositions: &'a [BoundComposition],
	) -> Self::Future<'a, Vec<Vec<F>>>
	where
		Self: 'a;

	/// Runs both futures; a device may overlap them.
	fn join<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Self::Future<'a, A>,
		b: Self::Future<'a, B>,
	) -> Self::Future<'a, (A, B)>;
	/// Runs all futures; a device may overlap them.
	fn join_all<'a, T: Send + 'a>(
		&self,
		futures: Vec<Self::Future<'a, T>>,
	) -> Self::Future<'a, Vec<T>>;
	/// Monadic bind: runs `f` on the result of `a` and continues with the future it returns.
	///
	/// Over handle-valued futures (`FieldVec`s) this is free on a device: the backend enqueues `a`,
	/// calls `f` with the handles, and keeps enqueuing, so the chain is one submission. A bind
	/// whose closure consumes a device-computed scalar (e.g. the `F` of `inner_product`) forces a
	/// hidden device-to-host sync inside `exec`.
	///
	/// `f` is opaque until its input exists: the backend can enqueue back-to-back but cannot fuse
	/// across it. Fusion needs an explicit op, such as `fold_pair_map_reduce`.
	fn then<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Self::Future<'a, A>,
		f: impl FnOnce(A) -> Self::Future<'a, B> + Send + 'a,
	) -> Self::Future<'a, B>;
	/// Runs the pipeline and returns its result: the synchronization point.
	fn exec<'a, T: Send + 'a>(&self, f: Self::Future<'a, T>) -> T;
}

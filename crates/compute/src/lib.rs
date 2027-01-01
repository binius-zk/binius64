// Copyright 2026-2027 The Binius Developers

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
//! which the host interpolates with `binius_ip_prover::sumcheck::round_evals::RoundEvals`.
//!
//! # Backends
//!
//! - [`ReferenceCompute`]: single-threaded scalar backend over `Vec<F>` with no direct Rayon
//!   dependency; other backend crates import its scalar helpers from [`mod@reference`].
//!
//! # Related crates
//!
//! - `binius-compute-fast`: packed-field SIMD and Rayon CPU backend (`FastCompute`) and operation
//!   benchmarks.
//! - `binius-math`: multilinear helpers and packed field buffers.
//! - `binius-ip-prover`: interactive polynomial protocol provers, including `Compute`-backed
//!   sumcheck and MLE-check provers in `binius_ip_prover::sumcheck::compute`.

#![warn(rustdoc::missing_crate_level_docs)]

#[cfg(any(test, feature = "test-utils"))]
pub mod fake;
pub mod reference;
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

/// A lazy compute backend for Binius64 prover operations over a binary field $F$.
///
/// `Compute` decouples prover control flow (sumcheck rounds, MLE-check interpolation,
/// Fiat-Shamir transcripts) from buffer storage and kernel execution. Implementations may keep
/// data in plain host vectors ([`ReferenceCompute`]), packed SIMD buffers (`FastCompute` in
/// `binius-compute-fast`), or a separate device memory space such as a GPU.
///
/// The trait is parameterized by the scalar field `F` (rather than making `F` an associated type)
/// so a single backend type can implement `Compute<F>` for multiple fields.
///
/// # Execution model
///
/// - **Eager uploads, lazy compute:** [`copy_field_from_host`](Self::copy_field_from_host) and
///   [`copy_words_from_host`](Self::copy_words_from_host) transfer data eagerly. All compute ops
///   and [`to_host`](Self::to_host) return a lazy [`Future`](Self::Future) that describes work
///   without running it until [`exec`](Self::exec) is called.
/// - **Combinators:** Compose independent futures with [`join`](Self::join) /
///   [`join_all`](Self::join_all) and dependent futures with [`then`](Self::then).
/// - **Borrow-checked lifetimes:** Futures borrow input slices ([`FieldSlice`](Self::FieldSlice),
///   [`WordSlice`](Self::WordSlice)) or mutable column slices (`&'a mut [Column<..>]`), so Rust's
///   borrow checker prevents host code from mutating or dropping a buffer while a future
///   referencing it is still in flight.
///
/// # Multilinear indexing convention
///
/// A [`FieldVec`](Self::FieldVec) (or [`FieldSlice`](Self::FieldSlice)) of length $2^n$ ($n \ge
/// 0$) stores the evaluations of an $n$-variate multilinear polynomial $f(X_0, \ldots, X_{n-1})$
/// over the Boolean hypercube $\\{0, 1\\}^n$ in little-endian bit order: entry
/// $i \in \\{0, \ldots, 2^n - 1\\}$ holds $f(i_0, \ldots, i_{n-1})$ where
/// $i = \sum_{k=0}^{n-1} i_k 2^k$ and $i_k \in \\{0, 1\\}$. Thus $X_0$ varies fastest, and the
/// highest variable $X_{n-1}$ selects between the lower half ($i < 2^{n-1}$) and upper half
/// ($i \ge 2^{n-1}$) of the buffer.
///
/// Because $F$ is a binary field ($\mathrm{char}(F) = 2$), subtraction equals addition
/// ($a - b = a + b$), and the equality-indicator polynomial over $\\{0, 1\\}^n$ is
///
/// $$
/// \widetilde{\mathrm{eq}}(x_0, \ldots, x_{n-1}; y_0, \ldots, y_{n-1})
///   = \prod_{k=0}^{n-1} \bigl((1 - x_k)(1 - y_k) + x_k y_k\bigr).
/// $$
pub trait Compute<F: BinaryField>: Sync {
	/// Owned backend-resident buffer of $2^n$ field elements ($n \ge 0$), representing an
	/// $n$-variate multilinear polynomial over $\\{0, 1\\}^n$ in little-endian vertex order.
	type FieldVec: Send;
	/// Lightweight, copyable read-only borrow of a [`FieldVec`](Self::FieldVec) valid for `'a`.
	type FieldSlice<'a>: Copy + Send + 'a;
	/// Owned backend-resident buffer of 64-bit [`Word`]s.
	type WordVec: Send;
	/// Lightweight, copyable read-only borrow of a [`WordVec`](Self::WordVec) valid for `'a`.
	type WordSlice<'a>: Copy + Send + 'a;
	/// Lazy description of backend work yielding `T` when driven to completion by
	/// [`exec`](Self::exec). May borrow backend buffers or host slices for lifetime `'a`.
	type Future<'a, T: Send + 'a>: Send + 'a;

	/// Eagerly uploads a host slice of field elements into a new backend-owned buffer.
	///
	/// Uploads are not pipelined; the returned [`FieldVec`](Self::FieldVec) is immediately ready
	/// for use in subsequent operations.
	///
	/// # Arguments
	///
	/// * `values` - Host slice of $2^n$ evaluations in little-endian hypercube order.
	///
	/// # Returns
	///
	/// An owned [`FieldVec`](Self::FieldVec) containing a copy of `values`.
	///
	/// # Preconditions
	///
	/// * `values.len()` must be a power of two (in particular, non-empty).
	fn copy_field_from_host(&self, values: &[F]) -> Self::FieldVec;

	/// Eagerly uploads a host slice of 64-bit words into a new backend-owned buffer.
	///
	/// Unlike [`copy_field_from_host`](Self::copy_field_from_host), `words.len()` does not need to
	/// be a power of two.
	///
	/// # Arguments
	///
	/// * `words` - Host slice of 64-bit words.
	///
	/// # Returns
	///
	/// An owned [`WordVec`](Self::WordVec) containing a copy of `words`.
	fn copy_words_from_host(&self, words: &[Word]) -> Self::WordVec;

	/// Borrows the entire contents of a field buffer as a read-only slice.
	///
	/// Zero-copy: does not allocate, synchronize, or enqueue backend work.
	///
	/// # Arguments
	///
	/// * `v` - Owned field buffer to borrow.
	///
	/// # Returns
	///
	/// A [`FieldSlice`](Self::FieldSlice) view over all elements of `v`.
	fn as_slice<'a>(&self, v: &'a Self::FieldVec) -> Self::FieldSlice<'a>;

	/// Borrows the entire contents of a word buffer as a read-only slice.
	///
	/// Zero-copy: does not allocate, synchronize, or enqueue backend work.
	///
	/// # Arguments
	///
	/// * `v` - Owned word buffer to borrow.
	///
	/// # Returns
	///
	/// A [`WordSlice`](Self::WordSlice) view over all words in `v`.
	fn as_word_slice<'a>(&self, v: &'a Self::WordVec) -> Self::WordSlice<'a>;

	/// Downloads a column's elements from backend memory to the host.
	///
	/// This is the only operation that exposes the contents of a field buffer to host code.
	/// Consumes `v` by value so a preceding fold (such as
	/// [`fold_highest_var`](Self::fold_highest_var)) can chain directly into a download via
	/// [`then`](Self::then) inside a single [`exec`](Self::exec).
	///
	/// # Arguments
	///
	/// * `v` - Owned or borrowed column of $2^n$ field elements.
	///
	/// # Returns
	///
	/// A future yielding a `Vec<F>` of length $2^n$ containing the column's elements in index
	/// order.
	fn to_host<'a>(
		&self,
		v: Column<Self::FieldVec, Self::FieldSlice<'a>>,
	) -> Self::Future<'a, Vec<F>>
	where
		Self: 'a;

	/// Computes the equality-indicator tensor expansion of `point` over $\\{0, 1\\}^n$.
	///
	/// For $r = (r_0, \ldots, r_{n-1}) \in F^n$ where $n$ is `point.len()`, produces the
	/// $2^n$-element buffer $y$ whose $i$-th entry (with binary expansion
	/// $i = \sum_{k=0}^{n-1} i_k 2^k$) is
	///
	/// $$
	/// y_i
	///   = \widetilde{\mathrm{eq}}(i_0, \ldots, i_{n-1}; r_0, \ldots, r_{n-1})
	///   = \prod_{k=0}^{n-1} \bigl((1 - i_k)(1 - r_k) + i_k r_k\bigr),
	/// $$
	///
	/// equivalently the Kronecker product
	/// $(1 - r_0, r_0) \otimes \cdots \otimes (1 - r_{n-1}, r_{n-1})$. When `point` is empty
	/// ($n = 0$), produces the length-1 buffer containing $1$.
	///
	/// # Arguments
	///
	/// * `point` - Coordinates $r = (r_0, \ldots, r_{n-1})$ of the expansion point.
	///
	/// # Returns
	///
	/// A future yielding an owned [`FieldVec`](Self::FieldVec) of length $2^n$.
	fn tensor_expand<'a>(&self, point: &'a [F]) -> Self::Future<'a, Self::FieldVec>
	where
		Self: 'a;

	/// Computes the inner product of two equal-length field slices.
	///
	/// Given slices $a, b$ of length $2^n$, computes
	///
	/// $$
	/// \langle a, b \rangle = \sum_{i=0}^{2^n - 1} a_i \cdot b_i.
	/// $$
	///
	/// # Arguments
	///
	/// * `a` - First slice of $2^n$ field elements.
	/// * `b` - Second slice of $2^n$ field elements.
	///
	/// # Returns
	///
	/// A future yielding the scalar sum $\langle a, b \rangle \in F$.
	///
	/// # Preconditions
	///
	/// * `a` and `b` must have the same length.
	fn inner_product<'a>(
		&self,
		a: Self::FieldSlice<'a>,
		b: Self::FieldSlice<'a>,
	) -> Self::Future<'a, F>
	where
		Self: 'a;

	/// Evaluates the $n$-variate multilinear polynomial `mle` at `point`.
	///
	/// Given hypercube evaluations $f(x) = v_i$ (where $v$ is `mle` and
	/// $x = (i_0, \ldots, i_{n-1}) \in \\{0, 1\\}^n$ satisfies $i = \sum_{k=0}^{n-1} i_k 2^k$) and
	/// coordinates $r = (r_0, \ldots, r_{n-1})$, computes
	///
	/// $$
	/// \widetilde{f}(r_0, \ldots, r_{n-1})
	///   = \sum_{x \in \\{0, 1\\}^n} f(x) \cdot \widetilde{\mathrm{eq}}(x; r).
	/// $$
	///
	/// This is a required operation rather than a composition of
	/// [`tensor_expand`](Self::tensor_expand) and [`inner_product`](Self::inner_product) via
	/// [`then`](Self::then) because [`inner_product`](Self::inner_product) borrows slices, and a
	/// tensor allocated inside a `then` closure cannot be borrowed beyond that closure; it also
	/// allows backends to evaluate using $O(\sqrt{2^n})$ auxiliary memory.
	///
	/// # Arguments
	///
	/// * `mle` - Evaluations of $f$ over $\\{0, 1\\}^n$ ($2^n$ elements in little-endian vertex
	///   order).
	/// * `point` - Evaluation point $r = (r_0, \ldots, r_{n-1})$.
	///
	/// # Returns
	///
	/// A future yielding $\widetilde{f}(r) \in F$.
	///
	/// # Preconditions
	///
	/// * `mle` must have length $2^n$, where $n$ is `point.len()`.
	fn evaluate_multilinear<'a>(
		&self,
		mle: Self::FieldSlice<'a>,
		point: &'a [F],
	) -> Self::Future<'a, F>
	where
		Self: 'a;

	/// Contracts the bit axis of a word slice by linearly combining each word's bits with
	/// `weights`.
	///
	/// Let $m$ be `words.len()` and $u_b$ be `weights[b]`. For each word index
	/// $i \in \\{0, \ldots, m - 1\\}$, computes
	///
	/// $$
	/// y_i = \sum_{b=0}^{63} \mathrm{bit}_b(w_i) \cdot u_b,
	/// $$
	///
	/// where $w_i$ is `words[i]` and $\mathrm{bit}_b(w) \in \\{0, 1\\}$ is its $b$-th
	/// least-significant bit (`Word::extract_bit(b)`). The output buffer $y$ is zero-padded to
	/// length $N$ (`m.next_power_of_two()`), so $y_i = 0$ for all $m \le i < N$.
	///
	/// # Arguments
	///
	/// * `words` - Read-only slice of $m$ 64-bit words.
	/// * `weights` - Per-bit field weights, one for each of the `Word::BITS` (64) bit positions.
	///
	/// # Returns
	///
	/// A future yielding an owned [`FieldVec`](Self::FieldVec) of length
	/// `words.len().next_power_of_two()`.
	fn fold_words<'a>(
		&self,
		words: Self::WordSlice<'a>,
		weights: &[F; Word::BITS],
	) -> Self::Future<'a, Self::FieldVec>
	where
		Self: 'a;

	/// Contracts the bit axis of each word slice in `words` against a shared `weights` vector.
	///
	/// Produces the same buffers in the same order as calling [`fold_words`](Self::fold_words) on
	/// each slice individually, while letting a backend preprocess `weights` once (for example,
	/// building Method-of-Four-Russians lookup tables once) and reuse that preprocessing across
	/// every slice in the batch.
	///
	/// # Arguments
	///
	/// * `words` - Read-only word slices to fold; slices may have different lengths, and an empty
	///   batch yields an empty `Vec`.
	/// * `weights` - Shared per-bit field weights, one for each of the `Word::BITS` (64) bit
	///   positions.
	///
	/// # Returns
	///
	/// A future yielding a `Vec` of owned [`FieldVec`](Self::FieldVec)s of the same length and
	/// order as `words`, where entry `i` has length `words[i].len().next_power_of_two()`.
	fn fold_words_batch<'a>(
		&self,
		words: &[Self::WordSlice<'a>],
		weights: &[F; Word::BITS],
	) -> Self::Future<'a, Vec<Self::FieldVec>>
	where
		Self: 'a;

	/// Binds the highest variable $X_{n-1}$ of an $n$-variate multilinear column to `r`.
	///
	/// Given an $n$-variate multilinear $f$ of length $2^n$ ($n \ge 1$), computes the
	/// $(n - 1)$-variate multilinear $g(X_0, \ldots, X_{n-2}) = f(X_0, \ldots, X_{n-2}, r)$, whose
	/// evaluations for $0 \le i < 2^{n-1}$ are
	///
	/// $$
	/// g_i = f_i + r \cdot (f_{i + 2^{n-1}} - f_i) = (1 - r) \cdot f_i + r \cdot f_{i + 2^{n-1}}.
	/// $$
	///
	/// Consumes `col` by value: a [`Column::Owned`] buffer may be folded in place and truncated,
	/// while a [`Column::Borrowed`] slice is folded into a freshly allocated owned buffer.
	///
	/// # Arguments
	///
	/// * `col` - Owned or borrowed column of length $2^n$.
	/// * `r` - Challenge scalar assigned to the highest variable $X_{n-1}$.
	///
	/// # Returns
	///
	/// A future yielding an owned [`FieldVec`](Self::FieldVec) of length $2^{n-1}$.
	///
	/// # Preconditions
	///
	/// * `col` must have at least one variable ($n \ge 1$, i.e., length at least 2).
	fn fold_highest_var<'a>(
		&self,
		col: Column<Self::FieldVec, Self::FieldSlice<'a>>,
		r: F,
	) -> Self::Future<'a, Self::FieldVec>
	where
		Self: 'a;

	/// Executes one sumcheck or MLE-check round in a single backend operation.
	///
	/// Optionally folds every column in `cols` on its highest variable by `r`, then evaluates all
	/// `compositions` over paired lower/upper halves of the resulting $n$-variable columns
	/// (optionally weighted by an equality-indicator tensor) and sums their sampled univariate
	/// evaluations.
	///
	/// # Mathematical specification
	///
	/// Let $L$ be the common log-length of the input columns, and let $n = L$ if `r` is `None` or
	/// $n = L - 1$ if `r` is `Some` (with $n \ge 1$).
	///
	/// **Optional fold:** If `r` is `Some(r)`, each column $c$ is folded on its highest variable
	/// to length $2^n$:
	///
	/// $$
	/// f_c(X_0, \ldots, X_{n-1}) = f_c^{\text{prev}}(X_0, \ldots, X_{n-1}, r).
	/// $$
	///
	/// Any [`Column::Borrowed`] entry in `cols` is read in place and replaced with the newly
	/// allocated [`Column::Owned`] folded buffer; [`Column::Owned`] entries are folded in place
	/// and truncated.
	///
	/// **Line construction:** For each pair index $i \in \\{0, \ldots, 2^{n-1} - 1\\}$ (with
	/// binary digits $(i_0, \ldots, i_{n-2})$) and each column $c$, let $a = f_{c, i}$ and
	/// $b = f_{c, i + 2^{n-1}}$. The pair defines a univariate line in $X_{n-1}$:
	///
	/// $$
	/// \ell_{c, i}(X) = (1 - X) \cdot a + X \cdot b,
	/// $$
	///
	/// with $\ell_{c, i}(1) = b$ and leading coefficient (evaluation at $\infty$)
	/// $\ell_{c, i}(\infty) = a + b$ (in characteristic 2).
	///
	/// **Optional equality weighting:** When `eq_point` is `Some(p)`, each pair $i$ receives the
	/// equality weight $w_i = \widetilde{\mathrm{eq}}(i_0, \ldots, i_{n-2}; p_0, \ldots,
	/// p_{n-2})$; when `eq_point` is `None`, $w_i = 1$.
	///
	/// **Map-reduce:** For each bound composition $(C, (c_0, \ldots, c_{k-1}))$ of degree
	/// $d \in \\{1, 2\\}$, define the round univariate polynomial
	///
	/// $$
	/// R(X) = \sum_{i=0}^{2^{n-1} - 1} w_i \cdot C\bigl(\ell_{c_0, i}(X), \ldots, \ell_{c_{k-1},
	/// i}(X)\bigr). $$
	///
	/// The returned inner vector for that composition has length $d$:
	///
	/// - Degree 1 ([`Composition::Identity`]): $[R(1)]$, where $R(1) = \sum_{i=0}^{2^{n-1} - 1} w_i
	///   \cdot \ell_{c_0, i}(1)$.
	/// - Degree 2 ([`Composition::BivariateProduct`], [`Composition::MulConstraint`],
	///   [`Composition::FracAddNumerator`]): $[R(1), R(\infty)]$, where
	///
	/// $$
	/// R(1) = \sum_{i=0}^{2^{n-1} - 1} w_i \cdot C\bigl(\ell_{c_0, i}(1), \ldots, \ell_{c_{k-1},
	/// i}(1)\bigr), $$
	///
	/// $$
	/// R(\infty) = \sum_{i=0}^{2^{n-1} - 1} w_i \cdot C_\infty\bigl(\ell_{c_0, i}(\infty), \ldots,
	/// \ell_{c_{k-1}, i}(\infty)\bigr), $$
	///
	/// and $C_\infty$ is the homogeneous degree-2 part ([`Composition::eval_infinity`]).
	///
	/// How `eq_point` weighting and fold fusion are realized is up to the backend (for example,
	/// `FastCompute` uses chunked split-eq reduction without materializing the full $2^{n-1}$
	/// tensor and fuses the fold into the map pass above packing width).
	///
	/// # Arguments
	///
	/// * `cols` - Non-empty slice of columns, all with the same log-length $L$. Mutated in place
	///   when `r` is `Some`.
	/// * `r` - Optional previous-round challenge used to fold the highest variable before reducing.
	/// * `eq_point` - Optional $(n - 1)$-coordinate point $p$ for equality-indicator weighting.
	/// * `compositions` - Bound compositions to evaluate in one shared pass over `cols`.
	///
	/// # Returns
	///
	/// A future yielding a `Vec<Vec<F>>` of length `compositions.len()`, where entry `j` has
	/// length `compositions[j].composition.degree()` containing $[R(1)]$ (degree 1) or
	/// $[R(1), R(\infty)]$ (degree 2) for `compositions[j]`.
	///
	/// # Preconditions
	///
	/// * `cols` must be non-empty, and all columns in `cols` must have the same log-length $L$.
	/// * $L \ge 1$ when `r` is `None`, and $L \ge 2$ when `r` is `Some` (so $n \ge 1$).
	/// * If `eq_point` is `Some(p)`, then `p.len() == n - 1`.
	/// * For each `bound` in `compositions`, `bound.cols.len() == bound.composition.n_in()` and
	///   every column index in `bound.cols` must be `< cols.len()`.
	fn fold_pair_map_reduce<'a, 's: 'a>(
		&self,
		cols: &'a mut [Column<Self::FieldVec, Self::FieldSlice<'s>>],
		r: Option<F>,
		eq_point: Option<&'a [F]>,
		compositions: &'a [BoundComposition],
	) -> Self::Future<'a, Vec<Vec<F>>>
	where
		Self: 'a;

	/// Composes two independent futures into one yielding `(A, B)`.
	///
	/// A backend may execute `a` and `b` concurrently (for example, on parallel CPU threads or
	/// independent device streams); no execution order between `a` and `b` is guaranteed.
	///
	/// # Arguments
	///
	/// * `a` - First independent future.
	/// * `b` - Second independent future.
	///
	/// # Returns
	///
	/// A future yielding `(a_out, b_out)`.
	fn join<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Self::Future<'a, A>,
		b: Self::Future<'a, B>,
	) -> Self::Future<'a, (A, B)>;

	/// Composes a vector of independent futures into one yielding their outputs in order.
	///
	/// A backend may execute the futures concurrently while preserving input order in the returned
	/// `Vec<T>`.
	///
	/// # Arguments
	///
	/// * `futures` - Independent futures to execute.
	///
	/// # Returns
	///
	/// A future yielding a `Vec<T>` of the same length as `futures`, where entry `i` is the output
	/// of `futures[i]`.
	fn join_all<'a, T: Send + 'a>(
		&self,
		futures: Vec<Self::Future<'a, T>>,
	) -> Self::Future<'a, Vec<T>>;

	/// Sequentially chains dependent work (monadic bind): runs `a`, passes its output to `f`, and
	/// continues with the future returned by `f`.
	///
	/// Over handle-valued futures (such as [`FieldVec`](Self::FieldVec)), this requires no host
	/// synchronization on a device backend: the backend enqueues `a`, calls `f` with the resulting
	/// handles, and continues enqueuing in one submission. If `f` consumes a device-computed host
	/// scalar (such as the `F` returned by [`inner_product`](Self::inner_product)), entering `f`
	/// forces an internal device-to-host sync inside [`exec`](Self::exec).
	///
	/// Because `f` is opaque until `a`'s output exists, a backend can enqueue work back-to-back
	/// across `then` but cannot fuse kernels across it. Kernel fusion requires a dedicated fused
	/// op such as [`fold_pair_map_reduce`](Self::fold_pair_map_reduce).
	///
	/// # Arguments
	///
	/// * `a` - Producer future whose output feeds `f`.
	/// * `f` - Continuation constructing the dependent future from `a`'s output.
	///
	/// # Returns
	///
	/// A future yielding the output of the future returned by `f`.
	fn then<'a, A: Send + 'a, B: Send + 'a>(
		&self,
		a: Self::Future<'a, A>,
		f: impl FnOnce(A) -> Self::Future<'a, B> + Send + 'a,
	) -> Self::Future<'a, B>;

	/// Drives a composed future pipeline to completion and returns its result.
	///
	/// This is the explicit host-backend synchronization boundary: no work described by `f` is
	/// guaranteed to start before `exec` is called, and all mutations to borrowed columns
	/// (`&mut [Column<..>]`) are visible once `exec` returns.
	///
	/// # Arguments
	///
	/// * `f` - Composed future to execute.
	///
	/// # Returns
	///
	/// The final value `T` produced by `f`.
	fn exec<'a, T: Send + 'a>(&self, f: Self::Future<'a, T>) -> T;
}

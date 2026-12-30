// Copyright 2026 The Binius Developers

//! A simulated device: buffers live in a backend-owned arena and host code sees them only through
//! explicit downloads. Kernels are traced into expression graphs and interpreted per element.

// Every op holds the arena lock for its whole body by design.
#![allow(clippy::significant_drop_tightening)]

use std::{
	collections::HashMap,
	iter::{Product, Sum},
	marker::PhantomData,
	ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign},
	sync::{Arc, Mutex},
};

use binius_core::word::Word;
use binius_field::{
	BinaryField, ExtensionField, Field, FieldOps,
	arithmetic_traits::{InvertOrZero, Square},
};
use binius_math::{inner_product::inner_product, multilinear::eq::eq_ind_partial_eval_scalars};

use crate::{Column, Compute, Lazy, PairKernel, reference};

/// Host/device traffic and dispatch counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
	/// Host-to-device copy calls.
	pub h2d_calls: usize,
	/// Elements (fields or words) copied host-to-device.
	pub h2d_elems: usize,
	/// Device-to-host copy calls, including reduction results.
	pub d2h_calls: usize,
	/// Elements copied device-to-host, including reduction results.
	pub d2h_elems: usize,
	/// Sync points (`exec` calls).
	pub execs: usize,
	/// Kernel launches.
	pub launches: usize,
	/// `then` closures that ran while device-computed scalars were pending: each would force a
	/// device-to-host sync in the middle of a pipeline.
	pub hidden_syncs: usize,
	/// One entry per `exec`, in order.
	pub per_exec: Vec<ExecStats>,
}

/// What one `exec` did. Each `exec` is itself one sync, at its return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecStats {
	/// Kernel launches (op nodes executed).
	pub launches: usize,
	/// Hidden syncs inside the pipeline.
	pub hidden_syncs: usize,
}

struct Arena<F> {
	fields: Vec<Vec<F>>,
	words: Vec<Vec<Word>>,
	stats: Stats,
	cur: ExecStats,
	/// Host-typed results of device data produced since the last sync.
	pending_scalars: usize,
}

/// An opaque device buffer of `2^log_len` field elements.
#[derive(Debug)]
pub struct FakeVec {
	id: usize,
	log_len: usize,
}

/// A borrowed view of a [`FakeVec`].
#[derive(Clone, Copy, Debug)]
pub struct FakeSlice<'a> {
	id: usize,
	_borrow: PhantomData<&'a FakeVec>,
}

/// A borrowed view of a device word buffer.
#[derive(Clone, Copy, Debug)]
pub struct FakeWords<'a> {
	id: usize,
	_borrow: PhantomData<&'a ()>,
}

/// The simulated device. Cloning shares the arena.
pub struct FakeDeviceCompute<F> {
	arena: Arc<Mutex<Arena<F>>>,
}

impl<F> Default for FakeDeviceCompute<F> {
	fn default() -> Self {
		let arena = Arena {
			fields: vec![],
			words: vec![],
			stats: Stats::default(),
			cur: ExecStats::default(),
			pending_scalars: 0,
		};
		Self {
			arena: Arc::new(Mutex::new(arena)),
		}
	}
}

impl<F: Field> FakeDeviceCompute<F> {
	/// The counters so far.
	pub fn stats(&self) -> Stats {
		self.arena.lock().unwrap().stats.clone()
	}

	fn upload(&self, values: Vec<F>) -> FakeVec {
		let mut arena = self.arena.lock().unwrap();
		arena.stats.h2d_calls += 1;
		arena.stats.h2d_elems += values.len();
		push(&mut arena, values)
	}
}

fn launch<F: Field>(arena: &Mutex<Arena<F>>) -> std::sync::MutexGuard<'_, Arena<F>> {
	let mut guard = arena.lock().unwrap();
	guard.stats.launches += 1;
	guard.cur.launches += 1;
	guard
}

const fn id(col: &Column<FakeVec, FakeSlice<'_>>) -> usize {
	match col {
		Column::Owned(v) => v.id,
		Column::Borrowed(s) => s.id,
	}
}

/// Binds the highest variable of `col`; a borrowed column becomes a fresh owned device buffer.
fn fold_col<F: Field>(arena: &mut Arena<F>, col: &mut Column<FakeVec, FakeSlice<'_>>, r: F) {
	match col {
		Column::Owned(v) => {
			reference::fold_highest_var(&mut arena.fields[v.id], r);
			v.log_len -= 1;
		}
		Column::Borrowed(s) => {
			let mut values = arena.fields[s.id].clone();
			reference::fold_highest_var(&mut values, r);
			*col = Column::Owned(push(arena, values));
		}
	}
}

/// Stores `values` as a new device buffer (a device-side result, no transfer).
fn push<F: Field>(arena: &mut Arena<F>, values: Vec<F>) -> FakeVec {
	arena.fields.push(values);
	let id = arena.fields.len() - 1;
	FakeVec {
		id,
		log_len: arena.fields[id].len().ilog2() as usize,
	}
}

impl<F: BinaryField> Compute<F> for FakeDeviceCompute<F> {
	type FieldVec = FakeVec;
	type FieldSlice<'a> = FakeSlice<'a>;
	type WordVec = usize;
	type WordSlice<'a> = FakeWords<'a>;
	type Future<'a, T: Send + 'a> = Lazy<'a, T>;

	fn copy_field_from_host(&self, values: &[F]) -> FakeVec {
		assert!(values.len().is_power_of_two());
		self.upload(values.to_vec())
	}

	fn copy_words_from_host(&self, words: &[Word]) -> usize {
		let mut arena = self.arena.lock().unwrap();
		arena.stats.h2d_calls += 1;
		arena.stats.h2d_elems += words.len();
		arena.words.push(words.to_vec());
		arena.words.len() - 1
	}

	fn as_slice<'a>(&self, v: &'a FakeVec) -> FakeSlice<'a> {
		FakeSlice {
			id: v.id,
			_borrow: PhantomData,
		}
	}

	fn as_word_slice<'a>(&self, v: &'a usize) -> FakeWords<'a> {
		FakeWords {
			id: *v,
			_borrow: PhantomData,
		}
	}

	fn to_host<'a>(&self, v: Column<FakeVec, FakeSlice<'a>>) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = arena.lock().unwrap();
			let out = arena.fields[id(&v)].clone();
			arena.stats.d2h_calls += 1;
			arena.stats.d2h_elems += out.len();
			arena.pending_scalars += 1;
			out
		})
	}

	fn tensor_expand<'a>(&self, point: &'a [F]) -> Lazy<'a, FakeVec> {
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = launch(&arena);
			push(&mut arena, eq_ind_partial_eval_scalars(point))
		})
	}

	fn inner_product<'a>(&self, a: FakeSlice<'a>, b: FakeSlice<'a>) -> Lazy<'a, F>
	where
		Self: 'a,
	{
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = launch(&arena);
			arena.stats.d2h_calls += 1;
			arena.stats.d2h_elems += 1;
			arena.pending_scalars += 1;
			inner_product(arena.fields[a.id].iter().copied(), arena.fields[b.id].iter().copied())
		})
	}

	fn evaluate_multilinear<'a>(&self, mle: FakeSlice<'a>, point: &'a [F]) -> Lazy<'a, F> {
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = launch(&arena);
			arena.stats.d2h_calls += 1;
			arena.stats.d2h_elems += 1;
			arena.pending_scalars += 1;
			let eq = eq_ind_partial_eval_scalars(point);
			inner_product(arena.fields[mle.id].iter().copied(), eq)
		})
	}

	fn fold_words<'a>(&self, words: FakeWords<'a>, weights: &[F; Word::BITS]) -> Lazy<'a, FakeVec>
	where
		Self: 'a,
	{
		let arena = self.arena.clone();
		let weights = *weights;
		Box::new(move || {
			let mut arena = launch(&arena);
			let out = reference::fold_words(&arena.words[words.id], &weights);
			push(&mut arena, out)
		})
	}

	fn fold_highest_var<'a>(&self, col: Column<FakeVec, FakeSlice<'a>>, r: F) -> Lazy<'a, FakeVec>
	where
		Self: 'a,
	{
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = launch(&arena);
			match col {
				Column::Owned(mut v) => {
					reference::fold_highest_var(&mut arena.fields[v.id], r);
					v.log_len -= 1;
					v
				}
				Column::Borrowed(s) => {
					let mut values = arena.fields[s.id].clone();
					reference::fold_highest_var(&mut values, r);
					push(&mut arena, values)
				}
			}
		})
	}

	fn fold_pair_map_reduce<'a, 's: 'a, K: PairKernel<F> + 'a>(
		&self,
		cols: &'a mut [Column<FakeVec, FakeSlice<'s>>],
		r: Option<F>,
		eq_point: Option<&'a [F]>,
		kernel: K,
	) -> Lazy<'a, Vec<F>>
	where
		Self: 'a,
	{
		let arena = self.arena.clone();
		Box::new(move || {
			let mut arena = launch(&arena);
			assert_eq!(cols.len(), kernel.n_in());
			let log_lens: Vec<usize> = cols
				.iter()
				.map(|c| arena.fields[id(c)].len().ilog2() as usize)
				.collect();
			let log_n = reference::round_log_len(&log_lens, r.is_some());
			if let Some(r) = r {
				cols.iter_mut().for_each(|col| fold_col(&mut arena, col, r));
			}
			// Trace the kernel once, then interpret the graph for every pair.
			let lo: Vec<Sym<F>> = (0..kernel.n_in()).map(|i| Sym::new(Node::Lo(i))).collect();
			let hi: Vec<Sym<F>> = (0..kernel.n_in()).map(|i| Sym::new(Node::Hi(i))).collect();
			let mut graph = vec![Sym::zero(); kernel.n_out()];
			let mut scratch = vec![Sym::zero(); kernel.scratch()];
			kernel.map(&lo, &hi, &mut scratch, &mut graph);

			let n = 1 << log_n;
			// The fake materializes eq; only SIMD avoids the full tensor.
			let eq = eq_point.map(eq_ind_partial_eval_scalars);
			let (mut lo, mut hi) = (vec![F::ZERO; kernel.n_in()], vec![F::ZERO; kernel.n_in()]);
			let mut sums = vec![F::ZERO; kernel.n_out()];
			let mut cache = EvalCache::default();
			for i in 0..n / 2 {
				for (c, col) in cols.iter().enumerate() {
					let col = &arena.fields[id(col)];
					(lo[c], hi[c]) = (col[i], col[i + n / 2]);
				}
				cache.clear();
				for (sum, g) in sums.iter_mut().zip(&graph) {
					*sum += g.eval(&lo, &hi, &mut cache) * eq.as_ref().map_or(F::ONE, |eq| eq[i]);
				}
			}
			arena.stats.d2h_calls += 1;
			arena.stats.d2h_elems += kernel.n_out();
			arena.pending_scalars += 1;
			sums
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
		let arena = self.arena.clone();
		Box::new(move || {
			let before = arena.lock().unwrap().pending_scalars;
			let a = a();
			{
				let mut arena = arena.lock().unwrap();
				if arena.pending_scalars > before {
					arena.pending_scalars = before;
					arena.stats.hidden_syncs += 1;
					arena.cur.hidden_syncs += 1;
				}
			}
			f(a)()
		})
	}

	fn exec<'a, T: Send + 'a>(&self, f: Lazy<'a, T>) -> T {
		self.arena.lock().unwrap().cur = ExecStats::default();
		let out = f();
		let mut arena = self.arena.lock().unwrap();
		arena.stats.execs += 1;
		arena.pending_scalars = 0;
		let cur = arena.cur;
		arena.stats.per_exec.push(cur);
		out
	}
}

enum Node<F> {
	Zero,
	One,
	Lo(usize),
	Hi(usize),
	Neg(Sym<F>),
	Add(Sym<F>, Sym<F>),
	Sub(Sym<F>, Sym<F>),
	Mul(Sym<F>, Sym<F>),
	Scale(Sym<F>, F),
	Square(Sym<F>),
	Invert(Sym<F>),
	Transpose {
		inputs: Arc<[Sym<F>]>,
		op: fn(&mut [F]),
		index: usize,
	},
}

/// A traced field element: a node of an expression graph over a pair's `lo` and `hi` entries.
struct Sym<F>(Arc<Node<F>>);

impl<F> Clone for Sym<F> {
	fn clone(&self) -> Self {
		Self(self.0.clone())
	}
}

/// Per-pair memoization tables for DAG evaluation of [`Sym`] graphs.
struct EvalCache<F> {
	nodes: HashMap<usize, F>,
	transposes: HashMap<usize, Vec<F>>,
}

impl<F> Default for EvalCache<F> {
	fn default() -> Self {
		Self {
			nodes: HashMap::new(),
			transposes: HashMap::new(),
		}
	}
}

impl<F> EvalCache<F> {
	fn clear(&mut self) {
		self.nodes.clear();
		self.transposes.clear();
	}
}

impl<F: Field> Sym<F> {
	fn new(node: Node<F>) -> Self {
		Self(Arc::new(node))
	}

	fn eval(&self, lo: &[F], hi: &[F], cache: &mut EvalCache<F>) -> F {
		let key = Arc::as_ptr(&self.0) as usize;
		if let Some(&val) = cache.nodes.get(&key) {
			return val;
		}
		let val = match &*self.0 {
			Node::Zero => F::ZERO,
			Node::One => F::ONE,
			Node::Lo(i) => lo[*i],
			Node::Hi(i) => hi[*i],
			Node::Neg(a) => -a.eval(lo, hi, cache),
			Node::Add(a, b) => a.eval(lo, hi, cache) + b.eval(lo, hi, cache),
			Node::Sub(a, b) => a.eval(lo, hi, cache) - b.eval(lo, hi, cache),
			Node::Mul(a, b) => a.eval(lo, hi, cache) * b.eval(lo, hi, cache),
			Node::Scale(a, c) => a.eval(lo, hi, cache) * *c,
			Node::Square(a) => Square::square(a.eval(lo, hi, cache)),
			Node::Invert(a) => a.eval(lo, hi, cache).invert_or_zero(),
			Node::Transpose { inputs, op, index } => {
				let group_key = Arc::as_ptr(inputs).cast::<()>() as usize;
				if let Some(vals) = cache.transposes.get(&group_key) {
					vals[*index]
				} else {
					let mut vals: Vec<F> = inputs.iter().map(|s| s.eval(lo, hi, cache)).collect();
					op(&mut vals);
					let out = vals[*index];
					cache.transposes.insert(group_key, vals);
					out
				}
			}
		};
		cache.nodes.insert(key, val);
		val
	}
}

impl<F: Field> Neg for Sym<F> {
	type Output = Self;
	fn neg(self) -> Self {
		Sym::new(Node::Neg(self))
	}
}

impl<F: Field> Add for Sym<F> {
	type Output = Self;
	fn add(self, rhs: Self) -> Self {
		Sym::new(Node::Add(self, rhs))
	}
}

impl<F: Field> Add<&Self> for Sym<F> {
	type Output = Self;
	fn add(self, rhs: &Self) -> Self {
		self + rhs.clone()
	}
}

impl<F: Field> AddAssign for Sym<F> {
	fn add_assign(&mut self, rhs: Self) {
		*self = self.clone() + rhs;
	}
}

impl<F: Field> AddAssign<&Self> for Sym<F> {
	fn add_assign(&mut self, rhs: &Self) {
		*self = self.clone() + rhs.clone();
	}
}

impl<F: Field> Sub for Sym<F> {
	type Output = Self;
	fn sub(self, rhs: Self) -> Self {
		Sym::new(Node::Sub(self, rhs))
	}
}

impl<F: Field> Sub<&Self> for Sym<F> {
	type Output = Self;
	fn sub(self, rhs: &Self) -> Self {
		self - rhs.clone()
	}
}

impl<F: Field> SubAssign for Sym<F> {
	fn sub_assign(&mut self, rhs: Self) {
		*self = self.clone() - rhs;
	}
}

impl<F: Field> SubAssign<&Self> for Sym<F> {
	fn sub_assign(&mut self, rhs: &Self) {
		*self = self.clone() - rhs.clone();
	}
}

impl<F: Field> Mul for Sym<F> {
	type Output = Self;
	fn mul(self, rhs: Self) -> Self {
		Sym::new(Node::Mul(self, rhs))
	}
}

impl<F: Field> Mul<&Self> for Sym<F> {
	type Output = Self;
	fn mul(self, rhs: &Self) -> Self {
		self * rhs.clone()
	}
}

impl<F: Field> MulAssign for Sym<F> {
	fn mul_assign(&mut self, rhs: Self) {
		*self = self.clone() * rhs;
	}
}

impl<F: Field> MulAssign<&Self> for Sym<F> {
	fn mul_assign(&mut self, rhs: &Self) {
		*self = self.clone() * rhs.clone();
	}
}

impl<F: Field> Mul<F> for Sym<F> {
	type Output = Self;
	fn mul(self, rhs: F) -> Self {
		Sym::new(Node::Scale(self, rhs))
	}
}

impl<F: Field> Sum for Sym<F> {
	fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
		iter.fold(Self::zero(), |acc, x| acc + x)
	}
}

impl<'a, F: Field> Sum<&'a Self> for Sym<F> {
	fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
		iter.fold(Self::zero(), |acc, x| acc + x)
	}
}

impl<F: Field> Product for Sym<F> {
	fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
		iter.fold(Self::one(), |acc, x| acc * x)
	}
}

impl<'a, F: Field> Product<&'a Self> for Sym<F> {
	fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
		iter.fold(Self::one(), |acc, x| acc * x)
	}
}

impl<F: Field> Square for Sym<F> {
	fn square(self) -> Self {
		Sym::new(Node::Square(self))
	}
}

impl<F: Field> InvertOrZero for Sym<F> {
	fn invert_or_zero(self) -> Self {
		Sym::new(Node::Invert(self))
	}
}

impl<F: Field> FieldOps for Sym<F> {
	type Scalar = F;

	fn zero() -> Self {
		Sym::new(Node::Zero)
	}

	fn one() -> Self {
		Sym::new(Node::One)
	}

	fn square_transpose<FSub: Field>(elems: &mut [Self])
	where
		F: ExtensionField<FSub>,
	{
		assert_eq!(elems.len(), <F as ExtensionField<FSub>>::DEGREE);
		let inputs: Arc<[Self]> = elems.iter().cloned().collect();
		for (index, elem) in elems.iter_mut().enumerate() {
			*elem = Sym::new(Node::Transpose {
				inputs: Arc::clone(&inputs),
				op: <F as ExtensionField<FSub>>::square_transpose,
				index,
			});
		}
	}
}

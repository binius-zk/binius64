// Copyright 2026-2027 The Binius Developers

//! Buffer pooling for prover working memory.
//!
//! The prover allocates many large, short-lived buffers. [`BufferPool`] recycles freed blocks
//! instead of returning them to the global allocator, handing out [`PoolVec`] buffers that return
//! their block to the pool on drop. See the [`buffer_pool`] module for the concrete implementation.
//!
//! [`Allocator`] and [`VecLike`] abstract over that machinery: an [`Allocator`] hands out
//! [`VecLike`] buffers, letting the prover's allocation code be written against `&impl Allocator`
//! rather than a concrete pool. `&BufferPool` is the primary [`Allocator`], producing [`PoolVec`]
//! buffers.
//!
//! [`CollectIntoAllocVec`] is the rayon seam over the same machinery: it collects a parallel
//! iterator straight into one of those buffers.

use std::{mem, mem::MaybeUninit, ops::DerefMut};

use rayon::prelude::*;

pub mod buffer_pool;

pub use buffer_pool::{BufferPool, PoolVec};

/// A source of [`VecLike`] buffers.
///
/// Abstracts the allocation seam so callers can be generic over how their working buffers are
/// backed. The primary implementation is `&BufferPool`, whose [`Vec`](Allocator::Vec) is
/// [`PoolVec`] — a buffer drawn from a recycling pool.
///
/// [`Send`] and [`Sync`] are required so allocators can be captured by compute futures and shared
/// across rayon tasks (e.g. the parallel fractional-addition GKR reduction); both `&BufferPool`
/// and `GlobalAllocator` are `Send + Sync`.
///
/// [`Copy`] is required because a caller often hands the same allocator to several things at once
/// — a channel and the Merkle prover inside it, say. An allocator handle is a pool reference or a
/// unit struct, so both implementors are already `Copy` and the bound costs them nothing.
pub trait Allocator: Send + Sync + Copy {
	/// The buffer type this allocator hands out for element type `T`.
	///
	/// It is a [`VecLike`] buffer, and [`VecLike`] implies [`BufferData`].
	/// It grows and shrinks in place, so it can back a `binius_math::FieldBuffer` directly.
	///
	/// It is also [`Send`] so the prover can move pooled buffers across rayon tasks (e.g. the
	/// parallel fractional-addition GKR reduction); every element type the prover pools is itself
	/// `Send`.
	type Vec<T: Send>: VecLike<T> + Send;

	/// Allocates an empty buffer with room for at least `capacity` elements of type `T`.
	fn alloc<T: Send>(&self, capacity: usize) -> Self::Vec<T>;
}

/// Collects a parallel iterator into a buffer drawn from an [`Allocator`].
///
/// The allocator's counterpart to [`IndexedParallelIterator::collect_into_vec`], which targets a
/// `&mut Vec` that a generic buffer is not. The buffer is sized to the iterator's length, and its
/// uninitialized capacity is written in parallel rather than zero-filled first.
pub trait CollectIntoAllocVec: IndexedParallelIterator {
	/// Allocates a buffer holding one element per item and fills it with the iterator's items.
	///
	/// ```
	/// use binius_alloc::{CollectIntoAllocVec, GlobalAllocator};
	/// use rayon::prelude::*;
	///
	/// let squares = (0..8usize).into_par_iter().map(|i| i * i);
	/// let buffer = squares.collect_into_alloc_vec(&GlobalAllocator);
	/// assert_eq!(&*buffer, &[0, 1, 4, 9, 16, 25, 36, 49]);
	/// ```
	fn collect_into_alloc_vec<A: Allocator>(self, alloc: &A) -> A::Vec<Self::Item>;
}

impl<I: IndexedParallelIterator> CollectIntoAllocVec for I {
	fn collect_into_alloc_vec<A: Allocator>(self, alloc: &A) -> A::Vec<Self::Item> {
		let len = self.len();
		let mut buffer = alloc.alloc::<Self::Item>(len);
		// The allocator may hand back more capacity than requested, so bound the spare slice to the
		// item count: a rayon zip yields as many items as its shorter side holds.
		self.zip(&mut buffer.spare_capacity_mut()[..len])
			.for_each(|(item, slot)| {
				slot.write(item);
			});
		// SAFETY: the two zipped sides are both `len` long, so the loop wrote each of the `len`
		// slots exactly once.
		unsafe { buffer.set_len(len) };
		buffer
	}
}

/// Backing store of a `binius_math::FieldBuffer` that can be shrunk in place.
///
/// This lives here, rather than in `binius-math`, so that it can be a bound on
/// [`Allocator::Vec`] — that bound is what lets generic allocation code back a `FieldBuffer` with
/// an allocator's buffer `A::Vec<P>` without threading a `where A::Vec<P>: BufferData<P>` clause
/// through every signature. `FieldBuffer::truncate` shrinks its backing store to match a smaller
/// `log_len`, so it is available only for the mutable backings that support that in place.
///
/// This trait is the shrinkable-store capability alone, and [`VecLike`] is that plus growth.
/// Three backings implement it:
///
/// - `Vec<T>` and [`PoolVec`] both shrink and grow, so both are [`VecLike`] as well.
/// - `&mut [T]` only shrinks, by re-slicing, which is what slice-backed sumcheck halves need.
pub trait BufferData<T>: DerefMut<Target = [T]> {
	/// Shrinks the store in place to its first `len` elements.
	///
	/// `len` must be at most the current length.
	fn truncate(&mut self, len: usize);
}

impl<T> BufferData<T> for Vec<T> {
	fn truncate(&mut self, len: usize) {
		Vec::truncate(self, len);
	}
}

impl<T> BufferData<T> for PoolVec<'_, T> {
	fn truncate(&mut self, len: usize) {
		PoolVec::truncate(self, len);
	}
}

impl<T> BufferData<T> for &mut [T] {
	fn truncate(&mut self, len: usize) {
		// A `&'a mut [T]` cannot be re-sliced in place through `&mut self`, so move it out and
		// slice the owned value back in.
		let full = mem::take(self);
		*self = &mut full[..len];
	}
}

/// A growable, `Vec`-like buffer.
///
/// Abstracts the buffer surface the prover uses: [`BufferData`] plus a subset of [`Vec`]'s API.
/// Implemented by `Vec<T>` and [`PoolVec`], with methods added as callers need them.
/// It is not meant to mirror all of [`Vec`].
pub trait VecLike<T>: BufferData<T> + Extend<T> {
	/// Returns the number of elements the buffer can hold without reallocating.
	fn capacity(&self) -> usize;

	/// Appends an element to the back of the buffer.
	fn push(&mut self, value: T);

	/// Clears the buffer, removing all elements while retaining its capacity.
	fn clear(&mut self);

	/// Resizes the buffer to `new_len`, filling any new slots with `value`.
	fn resize(&mut self, new_len: usize, value: T)
	where
		T: Clone;

	/// Appends all elements of `other` to the back of the buffer.
	fn extend_from_slice(&mut self, other: &[T])
	where
		T: Clone;

	/// Returns the spare capacity of the buffer as a slice of `MaybeUninit<T>`.
	fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>];

	/// Forces the length of the buffer to `new_len`.
	///
	/// # Safety
	///
	/// Same contract as [`Vec::set_len`]: `new_len` must be at most [`capacity`](Self::capacity)
	/// and the elements in `0..new_len` must be initialized.
	unsafe fn set_len(&mut self, new_len: usize);
}

impl<T> VecLike<T> for PoolVec<'_, T> {
	fn capacity(&self) -> usize {
		PoolVec::capacity(self)
	}

	fn push(&mut self, value: T) {
		PoolVec::push(self, value);
	}

	fn clear(&mut self) {
		PoolVec::clear(self);
	}

	fn resize(&mut self, new_len: usize, value: T)
	where
		T: Clone,
	{
		PoolVec::resize(self, new_len, value);
	}

	fn extend_from_slice(&mut self, other: &[T])
	where
		T: Clone,
	{
		PoolVec::extend_from_slice(self, other);
	}

	fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
		PoolVec::spare_capacity_mut(self)
	}

	unsafe fn set_len(&mut self, new_len: usize) {
		unsafe { PoolVec::set_len(self, new_len) }
	}
}

impl<'alloc> Allocator for &'alloc BufferPool {
	type Vec<T: Send> = PoolVec<'alloc, T>;

	fn alloc<T: Send>(&self, capacity: usize) -> Self::Vec<T> {
		// Copy the `&'alloc BufferPool` out of `&self` so the returned `PoolVec` borrows the pool
		// for `'alloc`, not merely for this call's `&self` borrow.
		let pool: &'alloc BufferPool = self;
		pool.alloc_vec(capacity)
	}
}

impl<T> VecLike<T> for Vec<T> {
	fn capacity(&self) -> usize {
		Vec::capacity(self)
	}

	fn push(&mut self, value: T) {
		Vec::push(self, value);
	}

	fn clear(&mut self) {
		Vec::clear(self);
	}

	fn resize(&mut self, new_len: usize, value: T)
	where
		T: Clone,
	{
		Vec::resize(self, new_len, value);
	}

	fn extend_from_slice(&mut self, other: &[T])
	where
		T: Clone,
	{
		Vec::extend_from_slice(self, other);
	}

	fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
		Vec::spare_capacity_mut(self)
	}

	unsafe fn set_len(&mut self, new_len: usize) {
		unsafe { Vec::set_len(self, new_len) }
	}
}

/// An [`Allocator`] that hands out ordinary heap-allocated [`Vec`]s.
///
/// The non-pooling counterpart to `&BufferPool`: every [`alloc`](Allocator::alloc) is a plain
/// [`Vec::with_capacity`], and each buffer is freed to the global allocator on drop.
#[derive(Debug, Default, Clone, Copy)]
pub struct GlobalAllocator;

impl Allocator for GlobalAllocator {
	type Vec<T: Send> = Vec<T>;

	fn alloc<T: Send>(&self, capacity: usize) -> Self::Vec<T> {
		Vec::with_capacity(capacity)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Fills a buffer through the [`VecLike`] surface, exercising an allocator generically.
	fn build<A: Allocator>(alloc: &A) -> A::Vec<u64> {
		let mut buffer = alloc.alloc::<u64>(4);
		assert!(buffer.capacity() >= 4);
		buffer.push(1);
		buffer.extend_from_slice(&[2, 3]);
		buffer.resize(5, 0);
		buffer
	}

	#[test]
	fn collect_into_alloc_vec_fills_the_whole_buffer() {
		// The pool rounds its blocks up, so 1000 items draw a buffer with spare slots past them.
		// Those slots must stay outside the collected length.
		let pool = BufferPool::new();
		let squares = (0..1000usize).into_par_iter().map(|i| (i * i) as u64);
		let buffer = squares.collect_into_alloc_vec(&&pool);
		assert_eq!(buffer.len(), 1000);
		assert!(
			buffer
				.iter()
				.enumerate()
				.all(|(i, &sq)| sq == (i * i) as u64)
		);
	}

	#[test]
	fn vec_truncates_through_buffer_data() {
		let mut buffer = vec![1u64, 2, 3, 4];
		BufferData::truncate(&mut buffer, 2);
		assert_eq!(&*buffer, &[1, 2]);
	}

	#[test]
	fn slice_truncates_through_buffer_data() {
		let mut owned = [1u64, 2, 3, 4];
		let mut buffer: &mut [u64] = &mut owned;
		BufferData::truncate(&mut buffer, 3);
		assert_eq!(buffer, &[1, 2, 3]);
	}

	#[test]
	fn global_allocator_backs_a_plain_vec() {
		let buffer = build(&GlobalAllocator);
		assert_eq!(&*buffer, &[1, 2, 3, 0, 0]);
	}

	#[test]
	fn buffer_pool_backs_a_pool_vec() {
		let pool = BufferPool::new();
		let buffer = build(&&pool);
		assert_eq!(&*buffer, &[1, 2, 3, 0, 0]);
	}
}

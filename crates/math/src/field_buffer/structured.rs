// Copyright 2026-2027 The Binius Developers

//! A field buffer whose nonzero values may be confined to one aligned block.

use std::ops::Deref;

use binius_alloc::{Allocator, VecLike};
use binius_field::PackedField;

use super::FieldBuffer;

/// A field buffer that may hold explicit values for only one aligned block, and zero elsewhere.
///
/// Passing the structure along lets a consumer that understands it skip the zeros, through
/// [`Self::into_block`]. A consumer that does not calls [`Self::materialize`].
#[derive(Debug, Clone)]
pub enum StructuredBuffer<P: PackedField, Data: Deref<Target = [P]>> {
	/// Every value held explicitly.
	Buffer(FieldBuffer<P, Data>),
	/// `inner` placed in block `index` of `2^log_n_blocks` equal blocks, and zero everywhere else.
	ZeroPadded {
		inner: Box<Self>,
		log_n_blocks: usize,
		/// Index in the range `0..1 << log_n_blocks`.
		index: usize,
	},
}

impl<P: PackedField, Data: Deref<Target = [P]>> StructuredBuffer<P, Data> {
	/// Returns the base-2 logarithm of the number of field elements.
	pub fn log_len(&self) -> usize {
		match self {
			Self::Buffer(buffer) => buffer.log_len(),
			Self::ZeroPadded {
				inner,
				log_n_blocks,
				..
			} => inner.log_len() + log_n_blocks,
		}
	}

	/// Returns the explicit block, and its index among the blocks of its size.
	///
	/// # Panics
	///
	/// Panics if any `ZeroPadded` index is out of range.
	pub fn into_block(self) -> (FieldBuffer<P, Data>, usize) {
		match self {
			Self::Buffer(buffer) => (buffer, 0),
			Self::ZeroPadded {
				inner,
				log_n_blocks,
				index,
			} => {
				assert!(
					index < 1 << log_n_blocks,
					"precondition: index must be below 2^log_n_blocks"
				);
				let log_inner_len = inner.log_len();
				let (block, inner_index) = inner.into_block();
				let index = (index << (log_inner_len - block.log_len())) + inner_index;
				(block, index)
			}
		}
	}
}

impl<P: PackedField, Data: VecLike<P>> StructuredBuffer<P, Data> {
	/// Writes out every value, zeros included, as one buffer.
	///
	/// A buffer already holding every value is returned with no copy.
	pub fn materialize<A>(self, alloc: &A) -> FieldBuffer<P, Data>
	where
		A: Allocator<Vec<P> = Data>,
	{
		match self {
			Self::Buffer(buffer) => buffer,
			padded => {
				let mut buffer = FieldBuffer::zeros_in(alloc, padded.log_len());
				let (block, index) = padded.into_block();
				let mut dst = buffer.chunk_mut(block.log_len(), index);
				if block.log_len() < P::LOG_WIDTH {
					dst.chunk().as_mut()[0] = P::from_scalars(block.iter_scalars());
				} else {
					dst.chunk().as_mut().copy_from_slice(block.as_ref());
				}
				drop(dst);
				buffer
			}
		}
	}
}

impl<P: PackedField, Data: Deref<Target = [P]>> From<FieldBuffer<P, Data>>
	for StructuredBuffer<P, Data>
{
	fn from(buffer: FieldBuffer<P, Data>) -> Self {
		Self::Buffer(buffer)
	}
}

#[cfg(test)]
mod tests {
	use binius_alloc::GlobalAllocator;
	use binius_field::{Field, PackedField, PackedGhash1x128b, PackedGhash4x128b};
	use rand::{SeedableRng, rngs::StdRng};

	use super::StructuredBuffer;
	use crate::{FieldBuffer, test_utils::random_field_buffer};

	/// Materializing a nested zero-padding matches placing the values by hand.
	fn check<P: PackedField>(log_inner: usize) {
		let mut rng = StdRng::seed_from_u64(0);
		let inner = random_field_buffer::<P>(&mut rng, log_inner);

		// The inner buffer at block 1 of 2, and that at block 2 of 4.
		let structured = StructuredBuffer::ZeroPadded {
			inner: Box::new(StructuredBuffer::ZeroPadded {
				inner: Box::new(inner.clone().into()),
				log_n_blocks: 1,
				index: 1,
			}),
			log_n_blocks: 2,
			index: 2,
		};
		assert_eq!(structured.log_len(), log_inner + 3);

		let offset = (2 * 2 + 1) << log_inner;
		let expected = FieldBuffer::<P>::from_values(
			&(0..1 << (log_inner + 3))
				.map(|i| {
					if (offset..offset + (1 << log_inner)).contains(&i) {
						inner.get(i - offset)
					} else {
						P::Scalar::ZERO
					}
				})
				.collect::<Vec<_>>(),
		);
		assert_eq!(structured.clone().into_block(), (inner, 2 * 2 + 1));
		assert_eq!(structured.materialize(&GlobalAllocator), expected);
	}

	#[test]
	fn materialize_matches_naive_placement() {
		for log_inner in 0..4 {
			check::<PackedGhash1x128b>(log_inner);
			check::<PackedGhash4x128b>(log_inner);
		}
	}
}

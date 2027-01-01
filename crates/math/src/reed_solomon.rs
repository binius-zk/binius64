// Copyright 2023-2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! [Reed–Solomon] codes over binary fields.
//!
//! See [`ReedSolomonCode`] for details.

use std::marker::PhantomData;

use binius_alloc::{Allocator, VecLike};
use binius_field::{BinaryField, PackedField};
use getset::CopyGetters;

use super::{FieldBuffer, FieldSlice, binary_subspace::BinarySubspace, ntt::AdditiveNTT};
use crate::ntt::{DomainContext, domain_context::GaoMateerOnTheFly};

/// [Reed–Solomon] codes over binary fields.
///
/// The Reed–Solomon code admits an efficient encoding algorithm over binary fields due to [LCH14].
/// The additive NTT encoding algorithm encodes messages interpreted as the coefficients of a
/// polynomial in a non-standard, novel polynomial basis and the codewords are the polynomial
/// evaluations over a linear subspace of the field. See the [binius-math] crate for more details.
///
/// [Reed–Solomon]: <https://en.wikipedia.org/wiki/Reed%E2%80%93Solomon_error_correction>
/// [LCH14]: <https://arxiv.org/abs/1404.3458>
#[derive(Debug, Clone, CopyGetters)]
pub struct ReedSolomonCode<F> {
	log_dimension: usize,
	#[get_copy = "pub"]
	log_inv_rate: usize,
	_marker: PhantomData<F>,
}

impl<F: BinaryField> ReedSolomonCode<F> {
	/// A code of the given dimension and rate, evaluated over the Gao-Mateer basis.
	///
	/// The evaluation domain is not a parameter: it is the Gao-Mateer basis of `log_dimension +
	/// log_inv_rate`, the same one [`GaoMateerOnTheFly`] and [`GaoMateerPreExpanded`] generate. A
	/// verifier can therefore rebuild the domain from the code's shape alone, without being told
	/// which basis the prover encoded over.
	///
	/// [`GaoMateerOnTheFly`]: crate::ntt::domain_context::GaoMateerOnTheFly
	/// [`GaoMateerPreExpanded`]: crate::ntt::domain_context::GaoMateerPreExpanded
	pub const fn new(log_dimension: usize, log_inv_rate: usize) -> Self {
		Self {
			log_dimension,
			log_inv_rate,
			_marker: PhantomData,
		}
	}

	/// The evaluation domain: the Gao-Mateer basis of [`Self::log_len`] dimensions.
	///
	/// Derived on demand rather than stored, so there is no way for it to disagree with the
	/// domain a prover or verifier generates from the same dimension.
	pub fn subspace(&self) -> BinarySubspace<F> {
		GaoMateerOnTheFly::<F>::generate(self.log_len()).subspace(self.log_len())
	}

	/// The dimension.
	pub const fn dim(&self) -> usize {
		1 << self.dim_bits()
	}

	pub const fn log_dim(&self) -> usize {
		self.log_dimension
	}

	pub const fn log_len(&self) -> usize {
		self.log_dimension + self.log_inv_rate
	}

	/// The block length.
	#[allow(clippy::len_without_is_empty)]
	pub const fn len(&self) -> usize {
		1 << (self.log_dimension + self.log_inv_rate)
	}

	/// The base-2 log of the dimension.
	const fn dim_bits(&self) -> usize {
		self.log_dimension
	}

	/// The reciprocal of the rate, ie. `self.len() / self.dim()`.
	pub const fn inv_rate(&self) -> usize {
		1 << self.log_inv_rate
	}

	/// Encodes a message with an interleaved Reed–Solomon code.
	///
	/// This function interprets the message as a batch of independent vectors and applies an
	/// interleaved Reed–Solomon.
	///
	/// Message entry `i` is the coefficient of the novel basis polynomial `X_{i >> log_batch_size}`
	/// of batch lane `i mod 2^log_batch_size`.
	///
	/// ## Preconditions
	///
	/// * `data.log_len()` must equal `log_dim() + log_batch_size`.
	/// * The NTT subspace must match the code's subspace.
	///
	/// ## Postconditions
	///
	/// * All elements in the output buffer are initialized with the encoded codeword.
	pub fn encode_batch<P, NTT, A>(
		&self,
		ntt: &NTT,
		data: FieldSlice<'_, P>,
		log_batch_size: usize,
		alloc: &A,
	) -> FieldBuffer<P, A::Vec<P>>
	where
		P: PackedField<Scalar = F>,
		NTT: AdditiveNTT<Field = F> + Sync,
		A: Allocator,
	{
		let log_output_len = self.log_dim() + log_batch_size + self.log_inv_rate;
		let message = FieldBuffer::from_view_with_capacity_in(alloc, data, log_output_len);
		self.encode_batch_in_place(ntt, message, log_batch_size)
	}

	/// Encodes a message that is already in an owned buffer, extending the buffer in place.
	///
	/// This is [`Self::encode_batch`] without the copy of the message: the caller writes the
	/// message into a buffer whose store has room for the whole codeword, and the codeword grows in
	/// that store.
	///
	/// ## Preconditions
	///
	/// * `message.log_len()` must equal `log_dim() + log_batch_size`.
	/// * The store of `message` must have room reserved for `2^(log_dim() + log_batch_size +
	///   log_inv_rate())` elements.
	/// * The NTT subspace must match the code's subspace.
	pub fn encode_batch_in_place<P, NTT, Data>(
		&self,
		ntt: &NTT,
		mut message: FieldBuffer<P, Data>,
		log_batch_size: usize,
	) -> FieldBuffer<P, Data>
	where
		P: PackedField<Scalar = F>,
		NTT: AdditiveNTT<Field = F> + Sync,
		Data: VecLike<P>,
	{
		assert_eq!(
			ntt.subspace(self.log_len()),
			self.subspace(),
			"precondition: NTT subspace must match code subspace"
		);
		assert_eq!(
			message.log_len(),
			self.log_dim() + log_batch_size,
			"precondition: message.log_len() must equal log_dim() + log_batch_size"
		);

		let _scope = tracing::trace_span!(
			"Reed-Solomon encode",
			log_len = self.log_len(),
			log_batch_size = log_batch_size,
			symbol_bits = F::N_BITS,
		)
		.entered();

		// The forward transform below skips its first `log_inv_rate` layers.
		// Each skipped layer would butterfly a coefficient with a zero pad:
		//
		//     u += v * twiddle; v += u;   with v = 0   =>   (c, 0) -> (c, c)
		//
		// That is one doubling per layer, so repeating the message does the skipped work.
		let log_output_len = self.log_dim() + log_batch_size + self.log_inv_rate;
		message.repeat_extend(log_output_len);

		ntt.forward_transform(message.as_mut_view(), self.log_inv_rate, log_batch_size);
		message
	}
}

#[cfg(test)]
mod tests {
	use binius_alloc::GlobalAllocator;
	use binius_field::{BinaryField, PackedField, PackedGhash1x128b, PackedGhash4x128b};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;
	use crate::{
		FieldBuffer,
		ntt::{NeighborsLastReference, domain_context::GaoMateerPreExpanded},
		test_utils::random_field_buffer,
	};

	fn test_encode_batch_helper<P: PackedField>(
		log_dim: usize,
		log_inv_rate: usize,
		log_batch_size: usize,
	) where
		P::Scalar: BinaryField,
	{
		let mut rng = StdRng::seed_from_u64(0);

		let rs_code = ReedSolomonCode::<P::Scalar>::new(log_dim, log_inv_rate);

		// The code's domain is the Gao-Mateer basis of its length, so the NTT generates the same.
		let domain_context = GaoMateerPreExpanded::<P::Scalar>::generate(rs_code.log_len());
		let ntt = NeighborsLastReference {
			domain_context: &domain_context,
		};

		// Generate random message buffer
		let message = random_field_buffer::<P>(&mut rng, log_dim + log_batch_size);

		// Test the new encode_batch interface
		let encoded_buffer =
			rs_code.encode_batch(&ntt, message.as_view(), log_batch_size, &GlobalAllocator);

		// Method 2: Reference implementation - apply NTT with zero-padded coefficients to the
		// message in natural order.
		let mut reference_buffer = FieldBuffer::zeros(rs_code.log_len() + log_batch_size);
		for (i, val) in message.iter_scalars().enumerate() {
			reference_buffer.set(i, val);
		}

		// Perform large NTT with zero-padded coefficients.
		ntt.forward_transform(reference_buffer.as_mut_view(), 0, log_batch_size);

		// Compare results
		assert_eq!(
			encoded_buffer.as_ref(),
			reference_buffer.as_ref(),
			"encode_batch_inplace result differs from reference NTT implementation"
		);
	}

	#[test]
	fn test_encode_batch_above_packing_width() {
		// Test with PackedGhash1x128b
		test_encode_batch_helper::<PackedGhash1x128b>(4, 2, 0);
		test_encode_batch_helper::<PackedGhash1x128b>(6, 2, 1);
		test_encode_batch_helper::<PackedGhash1x128b>(8, 3, 2);

		// Test with PackedGhash4x128b
		test_encode_batch_helper::<PackedGhash4x128b>(4, 2, 0);
		test_encode_batch_helper::<PackedGhash4x128b>(6, 2, 1);
		test_encode_batch_helper::<PackedGhash4x128b>(8, 3, 2);
	}

	#[test]
	fn test_encode_batch_below_packing_width() {
		// Test where message length is less than the packing width and codeword length is greater.
		test_encode_batch_helper::<PackedGhash4x128b>(1, 2, 0);
	}

	/// Pins the codeword-duplication identity that underlies Lifted FRI (oracle padding).
	///
	/// Lifting a message `π` of dimension `m` to a larger dimension `M = m + η` places entry `i` at
	/// index `i << η` and zeros elsewhere (`Stride_η`), so it is the coefficient of `X_{i · 2^η}`.
	/// The novel basis turns this into a *duplication* of the codeword: encoding the lifted
	/// message over the dimension-`M` code yields each entry of the dimension-`m` codeword
	/// repeated `2^η` times. This test asserts the contiguous form `Enc_M(Stride_η(π))[j] ==
	/// Enc_m(π)[j >> η]`, which is the index translation Lifted FRI's prover and verifier rely on.
	fn test_lift_duplicate_identity_helper<P: PackedField>(
		log_dim_small: usize,
		log_dim_large: usize,
		log_inv_rate: usize,
	) where
		P::Scalar: BinaryField,
	{
		assert!(log_dim_small <= log_dim_large);
		let eta = log_dim_large - log_dim_small;

		let mut rng = StdRng::seed_from_u64(0);

		// One shared NTT covers the larger code. Both codes evaluate over the Gao-Mateer basis, and
		// the smaller one's is a prefix of the larger one's, which is what the shared twiddles
		// expect -- a property the codes now have by construction rather than by wiring.
		let domain_context =
			GaoMateerPreExpanded::<P::Scalar>::generate(log_dim_large + log_inv_rate);
		let ntt = NeighborsLastReference {
			domain_context: &domain_context,
		};

		let rs_small = ReedSolomonCode::new(log_dim_small, log_inv_rate);
		let rs_large = ReedSolomonCode::new(log_dim_large, log_inv_rate);

		// Random message for the small code.
		let msg_small = random_field_buffer::<P>(&mut rng, log_dim_small);

		// Strided lift: entry `i` of the small message sits at `i << eta`, the rest are zero.
		let mut msg_large = FieldBuffer::<P>::zeros(log_dim_large);
		for (i, val) in msg_small.iter_scalars().enumerate() {
			msg_large.set(i << eta, val);
		}

		let enc_small = rs_small.encode_batch(&ntt, msg_small.as_view(), 0, &GlobalAllocator);
		let enc_large = rs_large.encode_batch(&ntt, msg_large.as_view(), 0, &GlobalAllocator);

		let small_scalars = enc_small.iter_scalars().collect::<Vec<_>>();
		let large_scalars = enc_large.iter_scalars().collect::<Vec<_>>();
		assert_eq!(small_scalars.len(), 1 << (log_dim_small + log_inv_rate));
		assert_eq!(large_scalars.len(), 1 << (log_dim_large + log_inv_rate));

		for (j, &large) in large_scalars.iter().enumerate() {
			assert_eq!(
				large,
				small_scalars[j >> eta],
				"lift identity failed at index {j} (eta = {eta})"
			);
		}
	}

	#[test]
	fn test_lift_duplicate_identity() {
		// eta = 0 degrades to plain equality.
		test_lift_duplicate_identity_helper::<PackedGhash1x128b>(6, 6, 2);
		// Non-trivial lifts of varying sizes.
		test_lift_duplicate_identity_helper::<PackedGhash1x128b>(4, 6, 2);
		test_lift_duplicate_identity_helper::<PackedGhash1x128b>(2, 8, 1);
		test_lift_duplicate_identity_helper::<PackedGhash1x128b>(0, 4, 3);
		// Same lifts with a wider packing width.
		test_lift_duplicate_identity_helper::<PackedGhash4x128b>(4, 8, 2);
	}
}

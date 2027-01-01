// Copyright 2024-2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use std::{
	arch::x86_64::*,
	mem,
	ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, Shr},
};

use binius_utils::{
	DeserializeBytes, FixedSizeSerializeBytes, SerializationError, SerializeBytes,
	bytes::{Buf, BufMut},
	serialization::{assert_enough_data_for, assert_enough_space_for},
};
use bytemuck::{Pod, Zeroable};
use rand::{distr::StandardUniform, prelude::*};

use super::m128::{M128, m128i_from_u128};
use crate::{
	BinaryField,
	divisible::{Divisible, impl_divisible_memcast, impl_divisible_self},
	packed_fields::primitive::PackedPrimitiveType,
	underlier::{SmallU, Underlier, impl_divisible_bitmask},
};

const fn u128_from_m128i(x: __m128i) -> u128 {
	// Static assertion that u128 and __m128i have equal alignment
	let _: [(); align_of::<u128>()] = [(); align_of::<__m128i>()];
	unsafe { mem::transmute(x) }
}

const fn m256i_from_u128s(lo: u128, hi: u128) -> __m256i {
	// TODO: use _mm256_set_m128i when const is stable
	// See: https://github.com/rust-lang/rust/issues/149298

	#[allow(unused)]
	#[repr(align(32))]
	struct Aligned2xm128i([__m128i; 2]);

	// Static assertion that Aligned2xm128i and __m256i have equal alignment
	let _: [(); align_of::<Aligned2xm128i>()] = [(); align_of::<__m256i>()];

	let lo_m128i = m128i_from_u128(lo);
	let hi_m128i = m128i_from_u128(hi);
	unsafe { mem::transmute::<Aligned2xm128i, __m256i>(Aligned2xm128i([lo_m128i, hi_m128i])) }
}

/// 256-bit value that is used for 256-bit SIMD operations
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct M256(pub(super) __m256i);

pub const fn m256_from_u128s(lo: u128, hi: u128) -> M256 {
	M256::from_u128s(lo, hi)
}

impl M256 {
	pub const fn from_equal_u128s(val: u128) -> Self {
		Self::from_u128s(val, val)
	}

	/// Builds an `M256` from its two 128-bit halves (`low` is the least-significant 128 bits) in a
	/// `const` context.
	pub const fn from_u128s(lo: u128, hi: u128) -> Self {
		Self(m256i_from_u128s(lo, hi))
	}
}

impl From<__m256i> for M256 {
	#[inline(always)]
	fn from(value: __m256i) -> Self {
		Self(value)
	}
}

impl From<[u128; 2]> for M256 {
	fn from(value: [u128; 2]) -> Self {
		Self(unsafe {
			_mm256_set_epi64x(
				(value[1] >> 64) as i64,
				value[1] as i64,
				(value[0] >> 64) as i64,
				value[0] as i64,
			)
		})
	}
}

impl From<u128> for M256 {
	fn from(value: u128) -> Self {
		Self::from([value, 0])
	}
}

impl From<u64> for M256 {
	fn from(value: u64) -> Self {
		Self::from(value as u128)
	}
}

impl From<u32> for M256 {
	fn from(value: u32) -> Self {
		Self::from(value as u128)
	}
}

impl From<u16> for M256 {
	fn from(value: u16) -> Self {
		Self::from(value as u128)
	}
}

impl From<u8> for M256 {
	fn from(value: u8) -> Self {
		Self::from(value as u128)
	}
}

impl<const N: usize> From<SmallU<N>> for M256 {
	fn from(value: SmallU<N>) -> Self {
		Self::from(value.val() as u128)
	}
}

impl From<M128> for M256 {
	fn from(value: M128) -> Self {
		// Zero-extend the 128-bit value into the least-significant half.
		Self::from([u128::from(value), 0])
	}
}

impl From<M256> for [u128; 2] {
	fn from(value: M256) -> Self {
		let lo = unsafe { _mm256_extracti128_si256::<0>(value.0) };
		let hi = unsafe { _mm256_extracti128_si256::<1>(value.0) };
		[u128_from_m128i(lo), u128_from_m128i(hi)]
	}
}

impl From<M256> for __m256i {
	#[inline(always)]
	fn from(value: M256) -> Self {
		value.0
	}
}

impl SerializeBytes for M256 {
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		assert_enough_space_for(&write_buf, std::mem::size_of::<Self>())?;

		let raw_values: [u128; 2] = (*self).into();

		for &val in &raw_values {
			write_buf.put_u128_le(val);
		}

		Ok(())
	}
}

impl DeserializeBytes for M256 {
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError>
	where
		Self: Sized,
	{
		assert_enough_data_for(&read_buf, size_of::<Self>())?;

		let raw_values = [read_buf.get_u128_le(), read_buf.get_u128_le()];

		Ok(Self::from(raw_values))
	}
}

impl FixedSizeSerializeBytes for M256 {
	const BYTE_SIZE: usize = 32;
}

impl_divisible_bitmask!(M256, 1, 2, 4);

impl Default for M256 {
	#[inline(always)]
	fn default() -> Self {
		Self(unsafe { _mm256_setzero_si256() })
	}
}

impl BitAnd for M256 {
	type Output = Self;

	#[inline(always)]
	fn bitand(self, rhs: Self) -> Self::Output {
		Self(unsafe { _mm256_and_si256(self.0, rhs.0) })
	}
}

impl BitAndAssign for M256 {
	#[inline(always)]
	fn bitand_assign(&mut self, rhs: Self) {
		*self = *self & rhs;
	}
}

impl BitOr for M256 {
	type Output = Self;

	#[inline(always)]
	fn bitor(self, rhs: Self) -> Self::Output {
		Self(unsafe { _mm256_or_si256(self.0, rhs.0) })
	}
}

impl BitOrAssign for M256 {
	#[inline(always)]
	fn bitor_assign(&mut self, rhs: Self) {
		*self = *self | rhs;
	}
}

impl BitXor for M256 {
	type Output = Self;

	#[inline(always)]
	fn bitxor(self, rhs: Self) -> Self::Output {
		Self(unsafe { _mm256_xor_si256(self.0, rhs.0) })
	}
}

impl BitXorAssign for M256 {
	#[inline(always)]
	fn bitxor_assign(&mut self, rhs: Self) {
		*self = *self ^ rhs;
	}
}

impl Not for M256 {
	type Output = Self;

	#[inline(always)]
	fn not(self) -> Self::Output {
		const ONES: M256 = M256::from_u128s(u128::MAX, u128::MAX);

		self ^ ONES
	}
}

impl Shr<usize> for M256 {
	type Output = Self;

	/// TODO: this is inefficient implementation
	#[inline(always)]
	fn shr(self, rhs: usize) -> Self::Output {
		match rhs {
			rhs if rhs >= 256 => Self::ZERO,
			0 => self,
			rhs => {
				let [mut low, mut high]: [u128; 2] = self.into();
				if rhs >= 128 {
					low = high >> (rhs - 128);
					high = 0;
				} else {
					low = (low >> rhs) + (high << (128usize - rhs));
					high >>= rhs;
				}
				[low, high].into()
			}
		}
	}
}
impl Shl<usize> for M256 {
	type Output = Self;

	/// TODO: this is inefficient implementation
	#[inline(always)]
	fn shl(self, rhs: usize) -> Self::Output {
		match rhs {
			rhs if rhs >= 256 => Self::ZERO,
			0 => self,
			rhs => {
				let [mut low, mut high]: [u128; 2] = self.into();
				if rhs >= 128 {
					high = low << (rhs - 128);
					low = 0;
				} else {
					high = (high << rhs) + (low >> (128usize - rhs));
					low <<= rhs;
				}
				[low, high].into()
			}
		}
	}
}

impl PartialEq for M256 {
	#[inline(always)]
	fn eq(&self, other: &Self) -> bool {
		unsafe {
			let pcmp = _mm256_cmpeq_epi32(self.0, other.0);
			let bitmask = _mm256_movemask_epi8(pcmp) as u32;
			bitmask == 0xffffffff
		}
	}
}

impl Eq for M256 {}

impl PartialOrd for M256 {
	fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for M256 {
	fn cmp(&self, other: &Self) -> std::cmp::Ordering {
		<[u128; 2]>::from(*self).cmp(&<[u128; 2]>::from(*other))
	}
}

impl std::hash::Hash for M256 {
	fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
		<[u128; 2]>::from(*self).hash(state);
	}
}

impl std::fmt::LowerHex for M256 {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		// Most-significant 128 bits first, zero-padded to its full width.
		let [low, high]: [u128; 2] = (*self).into();
		write!(f, "{high:032x}{low:032x}")
	}
}

impl Distribution<M256> for StandardUniform {
	fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> M256 {
		let val: [u128; 2] = rng.random();
		val.into()
	}
}

impl std::fmt::Display for M256 {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let data: [u128; 2] = (*self).into();
		write!(f, "{data:02X?}")
	}
}

impl std::fmt::Debug for M256 {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		write!(f, "M256({self})")
	}
}

impl Underlier for M256 {
	const LOG_BITS: usize = 8;
	const ZERO: Self = { Self::from_u128s(0, 0) };
	const ONE: Self = { Self::from_u128s(1, 0) };
	const ONES: Self = { Self::from_u128s(u128::MAX, u128::MAX) };

	fn interleave(self, other: Self, log_block_len: usize) -> (Self, Self) {
		let (a, b) = unsafe { interleave_bits(self.0, other.0, log_block_len) };
		(Self(a), Self(b))
	}

	#[inline]
	fn reverse_blocks(self, log_block_len: usize) -> Self {
		Self(unsafe { reverse_blocks(self.0, log_block_len) })
	}

	fn transpose(mut self, mut other: Self, log_block_len: usize) -> (Self, Self) {
		let (a, b) = unsafe { transpose_bits(self.0, other.0, log_block_len) };
		self.0 = a;
		other.0 = b;
		(self, other)
	}
}

unsafe impl Zeroable for M256 {}

unsafe impl Pod for M256 {}

unsafe impl Send for M256 {}

unsafe impl Sync for M256 {}

impl<Scalar: BinaryField> From<__m256i> for PackedPrimitiveType<M256, Scalar> {
	fn from(value: __m256i) -> Self {
		Self::from(M256::from(value))
	}
}

impl<Scalar: BinaryField> From<[u128; 2]> for PackedPrimitiveType<M256, Scalar> {
	fn from(value: [u128; 2]) -> Self {
		Self::from(M256::from(value))
	}
}

impl<Scalar: BinaryField> From<PackedPrimitiveType<M256, Scalar>> for __m256i {
	fn from(value: PackedPrimitiveType<M256, Scalar>) -> Self {
		value.to_underlier().into()
	}
}

#[inline]
unsafe fn reverse_blocks(x: __m256i, log_block_len: usize) -> __m256i {
	// Only a block as long as the whole register stays in place.
	if log_block_len == 8 {
		return x;
	}
	unsafe {
		// Reverse the order of the blocks of at least a byte within each 128-bit lane.
		// XOR-ing a byte index with `16 - block_bytes` reverses the block order.
		let block_bytes = 1 << (log_block_len.clamp(3, 7) - 3);
		let identity = _mm256_broadcastsi128_si256(_mm_set_epi8(
			15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
		));
		let shuffle = _mm256_xor_si256(identity, _mm256_set1_epi8((16 - block_bytes) as i8));
		let mut x = _mm256_shuffle_epi8(x, shuffle);

		// Then reverse the blocks within each byte.
		if log_block_len == 0 {
			x = swap_adjacent_bits::<1>(x, _mm256_set1_epi8(0x55));
		}
		if log_block_len <= 1 {
			x = swap_adjacent_bits::<2>(x, _mm256_set1_epi8(0x33));
		}
		if log_block_len <= 2 {
			x = swap_adjacent_bits::<4>(x, _mm256_set1_epi8(0x0f));
		}

		// Finally swap the two 128-bit lanes.
		_mm256_permute4x64_epi64::<0b01_00_11_10>(x)
	}
}

#[inline]
unsafe fn swap_adjacent_bits<const BLOCK_LEN: i32>(x: __m256i, mask: __m256i) -> __m256i {
	unsafe {
		let high = _mm256_and_si256(_mm256_srli_epi64::<BLOCK_LEN>(x), mask);
		let low = _mm256_slli_epi64::<BLOCK_LEN>(_mm256_and_si256(x, mask));
		_mm256_or_si256(high, low)
	}
}

#[inline]
unsafe fn interleave_bits(a: __m256i, b: __m256i, log_block_len: usize) -> (__m256i, __m256i) {
	match log_block_len {
		0 => unsafe {
			let mask = _mm256_set1_epi8(0x55i8);
			interleave_bits_imm::<1>(a, b, mask)
		},
		1 => unsafe {
			let mask = _mm256_set1_epi8(0x33i8);
			interleave_bits_imm::<2>(a, b, mask)
		},
		2 => unsafe {
			let mask = _mm256_set1_epi8(0x0fi8);
			interleave_bits_imm::<4>(a, b, mask)
		},
		3 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0, 15, 13, 11, 9, 7, 5, 3, 1,
				14, 12, 10, 8, 6, 4, 2, 0,
			);
			let a = _mm256_shuffle_epi8(a, shuffle);
			let b = _mm256_shuffle_epi8(b, shuffle);
			let a_prime = _mm256_unpacklo_epi8(a, b);
			let b_prime = _mm256_unpackhi_epi8(a, b);
			(a_prime, b_prime)
		},
		4 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0, 15, 14, 11, 10, 7, 6, 3, 2,
				13, 12, 9, 8, 5, 4, 1, 0,
			);
			let a = _mm256_shuffle_epi8(a, shuffle);
			let b = _mm256_shuffle_epi8(b, shuffle);
			let a_prime = _mm256_unpacklo_epi16(a, b);
			let b_prime = _mm256_unpackhi_epi16(a, b);
			(a_prime, b_prime)
		},
		5 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 14, 13, 12, 7, 6, 5, 4, 11, 10, 9, 8, 3, 2, 1, 0, 15, 14, 13, 12, 7, 6, 5, 4,
				11, 10, 9, 8, 3, 2, 1, 0,
			);
			let a = _mm256_shuffle_epi8(a, shuffle);
			let b = _mm256_shuffle_epi8(b, shuffle);
			let a_prime = _mm256_unpacklo_epi32(a, b);
			let b_prime = _mm256_unpackhi_epi32(a, b);
			(a_prime, b_prime)
		},
		6 => unsafe {
			let a_prime = _mm256_unpacklo_epi64(a, b);
			let b_prime = _mm256_unpackhi_epi64(a, b);
			(a_prime, b_prime)
		},
		7 => unsafe {
			let a_prime = _mm256_permute2x128_si256(a, b, 0x20);
			let b_prime = _mm256_permute2x128_si256(a, b, 0x31);
			(a_prime, b_prime)
		},
		_ => panic!("unsupported block length"),
	}
}

#[inline]
unsafe fn transpose_bits(a: __m256i, b: __m256i, log_block_len: usize) -> (__m256i, __m256i) {
	match log_block_len {
		0..=3 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0, 15, 13, 11, 9, 7, 5, 3, 1,
				14, 12, 10, 8, 6, 4, 2, 0,
			);
			let (mut a, mut b) = transpose_with_shuffle(a, b, shuffle);
			for log_block_len in (log_block_len..3).rev() {
				(a, b) = interleave_bits(a, b, log_block_len);
			}

			(a, b)
		},
		4 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0, 15, 14, 11, 10, 7, 6, 3, 2,
				13, 12, 9, 8, 5, 4, 1, 0,
			);

			transpose_with_shuffle(a, b, shuffle)
		},
		5 => unsafe {
			let shuffle = _mm256_set_epi8(
				15, 14, 13, 12, 7, 6, 5, 4, 11, 10, 9, 8, 3, 2, 1, 0, 15, 14, 13, 12, 7, 6, 5, 4,
				11, 10, 9, 8, 3, 2, 1, 0,
			);

			transpose_with_shuffle(a, b, shuffle)
		},
		6 => unsafe {
			let (a, b) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));

			(_mm256_permute4x64_epi64(a, 0b11011000), _mm256_permute4x64_epi64(b, 0b11011000))
		},
		7 => unsafe {
			(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31))
		},
		_ => panic!("unsupported block length"),
	}
}

#[inline(always)]
unsafe fn transpose_with_shuffle(a: __m256i, b: __m256i, shuffle: __m256i) -> (__m256i, __m256i) {
	unsafe {
		let a = _mm256_shuffle_epi8(a, shuffle);
		let b = _mm256_shuffle_epi8(b, shuffle);

		let (a, b) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));

		(_mm256_permute4x64_epi64(a, 0b11011000), _mm256_permute4x64_epi64(b, 0b11011000))
	}
}

#[inline]
unsafe fn interleave_bits_imm<const BLOCK_LEN: i32>(
	a: __m256i,
	b: __m256i,
	mask: __m256i,
) -> (__m256i, __m256i) {
	unsafe {
		let t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64::<BLOCK_LEN>(a), b), mask);
		let a_prime = _mm256_xor_si256(a, _mm256_slli_epi64::<BLOCK_LEN>(t));
		let b_prime = _mm256_xor_si256(b, t);
		(a_prime, b_prime)
	}
}

// Reflexive `Divisible<Self>`, needed by the width-one `PackedPrimitiveType<M256, _>` packing whose
// scalar (e.g. `GhashSq256b`) is itself `M256`-backed.
impl_divisible_self!(M256);

impl_divisible_memcast!(
	M256,
	M128 => |val| unsafe { M256(_mm256_broadcastsi128_si256(val.0)) },
	u128 => |val| Divisible::<M128>::broadcast(M128::from(val)),
	u64 => |val| unsafe { M256(_mm256_set1_epi64x(val as i64)) },
	u32 => |val| unsafe { M256(_mm256_set1_epi32(val as i32)) },
	u16 => |val| unsafe { M256(_mm256_set1_epi16(val as i16)) },
	u8 => |val| unsafe { M256(_mm256_set1_epi8(val as i8)) },
);

#[cfg(test)]
mod tests {
	use binius_utils::bytes::BytesMut;
	use proptest::{arbitrary::any, proptest};
	use rand::{SeedableRng, rngs::StdRng};

	use super::*;

	fn check_roundtrip<T>(val: M256)
	where
		T: From<M256>,
		M256: From<T>,
	{
		assert_eq!(M256::from(T::from(val)), val);
	}

	#[test]
	fn test_constants() {
		assert_eq!(M256::default(), M256::ZERO);
		assert_eq!(M256::from(0u128), M256::ZERO);
		assert_eq!(M256::from([1u128, 0u128]), M256::ONE);
	}

	#[derive(Default)]
	struct ByteData([u128; 2]);

	impl ByteData {
		const fn get_bit(&self, i: usize) -> u8 {
			if self.0[i / 128] & (1u128 << (i % 128)) == 0 {
				0
			} else {
				1
			}
		}

		fn set_bit(&mut self, i: usize, val: u8) {
			self.0[i / 128] &= !(1 << (i % 128));
			self.0[i / 128] |= (val as u128) << (i % 128);
		}
	}

	impl From<ByteData> for M256 {
		fn from(value: ByteData) -> Self {
			let vals: [u128; 2] = unsafe { std::mem::transmute(value) };
			vals.into()
		}
	}

	impl From<[u128; 2]> for ByteData {
		fn from(value: [u128; 2]) -> Self {
			unsafe { std::mem::transmute(value) }
		}
	}

	impl Shl<usize> for ByteData {
		type Output = Self;

		fn shl(self, rhs: usize) -> Self::Output {
			let mut result = Self::default();
			for i in 0..256 {
				if i >= rhs {
					result.set_bit(i, self.get_bit(i - rhs));
				}
			}

			result
		}
	}

	impl Shr<usize> for ByteData {
		type Output = Self;

		fn shr(self, rhs: usize) -> Self::Output {
			let mut result = Self::default();
			for i in 0..256 {
				if i + rhs < 256 {
					result.set_bit(i, self.get_bit(i + rhs));
				}
			}

			result
		}
	}

	fn get(value: M256, log_block_len: usize, index: usize) -> M256 {
		let block_bits = 1 << log_block_len;
		let mask = !M256::ZERO >> (M256::BITS - block_bits);
		(value >> (index << log_block_len)) & mask
	}

	proptest! {
		#[test]
		#[allow(clippy::tuple_array_conversions)] // false positive
		fn test_conversion(a in any::<u128>(), b in any::<u128>()) {
			check_roundtrip::<[u128; 2]>([a, b].into());
			check_roundtrip::<__m256i>([a, b].into());
		}

		#[test]
		fn test_binary_bit_operations([a, b, c, d] in any::<[u128;4]>()) {
			assert_eq!(M256::from([a & b, c & d]), M256::from([a, c]) & M256::from([b, d]));
			assert_eq!(M256::from([a | b, c | d]), M256::from([a, c]) | M256::from([b, d]));
			assert_eq!(M256::from([a ^ b, c ^ d]), M256::from([a, c]) ^ M256::from([b, d]));
		}

		#[test]
		#[allow(clippy::tuple_array_conversions)] // false positive
		fn test_negate(a in any::<u128>(), b in any::<u128>()) {
			assert_eq!(M256::from([!a, ! b]), !M256::from([a, b]));
		}

		#[test]
		fn test_shifts(a in any::<[u128; 2]>(), rhs in 0..255usize) {
			assert_eq!(M256::from(a) << rhs, M256::from(ByteData::from(a) << rhs));
			assert_eq!(M256::from(a) >> rhs, M256::from(ByteData::from(a) >> rhs));
		}

		#[test]
		fn test_interleave_bits(a in any::<[u128; 2]>(), b in any::<[u128; 2]>(), height in 0usize..8) {
			let a = M256::from(a);
			let b = M256::from(b);
			let (c, d) = unsafe {interleave_bits(a.0, b.0, height)};
			let (c, d) = (M256::from(c), M256::from(d));

			let block_len = 1usize << height;
			for i in (0..256/block_len).step_by(2) {
				assert_eq!(get(c, height, i), get(a, height, i));
				assert_eq!(get(c, height, i+1), get(b, height, i));
				assert_eq!(get(d, height, i), get(a, height, i+1));
				assert_eq!(get(d, height, i+1), get(b, height, i+1));
			}
		}
	}

	#[test]
	fn test_eq() {
		let a = M256::from(0u128);
		let b = M256::from(42u128);
		let c = M256::from(u128::MAX);
		let d = M256::from([u128::MAX, u128::MAX]);

		assert_eq!(a, a);
		assert_eq!(b, b);
		assert_eq!(c, c);
		assert_eq!(d, d);

		assert_ne!(a, b);
		assert_ne!(a, c);
		assert_ne!(a, d);
		assert_ne!(b, c);
		assert_ne!(b, d);
		assert_ne!(c, d);
	}

	#[test]
	fn test_serialize_and_deserialize_m256() {
		let mut rng = StdRng::from_seed([0; 32]);

		let original_value = M256::from([rng.random::<u128>(), rng.random::<u128>()]);

		let mut buf = BytesMut::new();
		original_value.serialize(&mut buf).unwrap();

		let deserialized_value = M256::deserialize(buf.freeze()).unwrap();

		assert_eq!(original_value, deserialized_value);
	}
}

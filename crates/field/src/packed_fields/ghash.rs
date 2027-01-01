// Copyright 2024-2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use crate::{
	Ghash128b,
	arch::{
		GhashInvert1x, GhashInvert2x, GhashInvert4x, GhashMulX1x, GhashMulX2x, GhashMulX4x,
		GhashSquare1x, GhashSquare2x, GhashSquare4x, GhashWideMul1x, GhashWideMul2x,
		GhashWideMul4x, M128, M256, M512, portable::packed_macros::*,
	},
	arithmetic_traits::impl_mul_x_with,
};

define_packed_binary_field!(
	PackedGhash1x128b,
	Ghash128b,
	M128,
	(GhashSquare1x),
	(GhashInvert1x),
	(GhashWideMul1x)
);

define_packed_binary_field!(
	PackedGhash2x128b,
	Ghash128b,
	M256,
	(GhashSquare2x),
	(GhashInvert2x),
	(GhashWideMul2x)
);

define_packed_binary_field!(
	PackedGhash4x128b,
	Ghash128b,
	M512,
	(GhashSquare4x),
	(GhashInvert4x),
	(GhashWideMul4x)
);

// Scaling by `X` is not a multiply, so it wires through its own strategy rather than a slot of the
// packing definition -- only the GHASH packings have one.
impl_mul_x_with!(PackedGhash1x128b @ GhashMulX1x);
impl_mul_x_with!(PackedGhash2x128b @ GhashMulX2x);
impl_mul_x_with!(PackedGhash4x128b @ GhashMulX4x);

#[cfg(test)]
mod tests {
	use proptest::{arbitrary::any, proptest};

	use super::*;
	use crate::{
		Ghash128b, MulX, PackedField, packed_fields::test_utils::packed_field_tests,
		underlier::UnderlierView,
	};

	fn check_get_set<const WIDTH: usize, PT>(a: [u128; WIDTH], b: [u128; WIDTH])
	where
		PT: PackedField<Scalar = Ghash128b> + UnderlierView<Underlier: From<[u128; WIDTH]>>,
	{
		let mut val = PT::from_underlier(a.into());
		for i in 0..WIDTH {
			assert_eq!(val.get(i), Ghash128b::from(a[i]));
			val.set(i, Ghash128b::from(b[i]));
			assert_eq!(val.get(i), Ghash128b::from(b[i]));
		}
	}

	/// Scaling by `X` must agree with multiplying by the field element `X` in every lane.
	///
	/// The multiply is an independent oracle: it runs the product and the modular reduction, none
	/// of which the scaling touches.
	fn check_mul_x<P>(underlier: P::Underlier)
	where
		P: PackedField<Scalar = Ghash128b> + UnderlierView + MulX,
	{
		let packed = P::from_underlier(underlier);
		let scaled = packed.mul_x();
		let x = Ghash128b::new(2);

		for i in 0..P::WIDTH {
			assert_eq!(scaled.get(i), packed.get(i) * x, "lane {i}");
		}
	}

	proptest! {
		#[test]
		fn test_get_set_256(a in any::<[u128; 2]>(), b in any::<[u128; 2]>()) {
			check_get_set::<2, PackedGhash2x128b>(a, b);
		}

		#[test]
		fn test_get_set_512(a in any::<[u128; 4]>(), b in any::<[u128; 4]>()) {
			check_get_set::<4, PackedGhash4x128b>(a, b);
		}

		#[test]
		#[allow(clippy::useless_conversion)] // the conversion depends on the target platform
		fn mul_x_is_multiplication_by_x_1x(a in any::<u128>()) {
			check_mul_x::<PackedGhash1x128b>(a.into());
		}

		#[test]
		fn mul_x_is_multiplication_by_x_2x(a in any::<[u128; 2]>()) {
			check_mul_x::<PackedGhash2x128b>(a.into());
		}

		#[test]
		fn mul_x_is_multiplication_by_x_4x(a in any::<[u128; 4]>()) {
			check_mul_x::<PackedGhash4x128b>(a.into());
		}
	}

	packed_field_tests!(ghash_1x128b, PackedGhash1x128b);
	packed_field_tests!(ghash_2x128b, PackedGhash2x128b);
	packed_field_tests!(ghash_4x128b, PackedGhash4x128b);

	#[test]
	fn test_wide_mul_zero_inputs() {
		use super::PackedGhash1x128b as P;
		use crate::{WideMul, field::FieldOps};

		let zero = P::default();
		let one = P::one();

		assert_eq!(P::reduce(P::wide_mul(zero, zero)), zero);
		assert_eq!(P::reduce(P::wide_mul(zero, one)), zero);
		assert_eq!(P::reduce(P::wide_mul(one, zero)), zero);
		assert_eq!(P::reduce(P::wide_mul(one, one)), one);

		let wide_zero = <P as WideMul>::Output::default();
		assert_eq!(P::reduce(wide_zero), zero);
	}

	#[test]
	fn test_wide_mul_single_accumulation() {
		use rand::{SeedableRng, rngs::StdRng};

		use super::PackedGhash1x128b as P;
		use crate::{Random, WideMul};

		let mut rng = StdRng::seed_from_u64(77);
		let a = P::random(&mut rng);
		let b = P::random(&mut rng);

		let wide = P::wide_mul(a, b);
		let sum = wide + <P as WideMul>::Output::default();
		assert_eq!(P::reduce(sum), a * b);
	}
}

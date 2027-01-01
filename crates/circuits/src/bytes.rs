// Copyright 2025 Irreducible Inc.
// Copyright 2027 The Binius Developers
//! Byte manipulation circuits for Binius64.
//!
//! This module provides utility functions for byte-level operations on 64-bit words,
//! including byte swapping (endianness conversion).

use binius_frontend::{CircuitBuilder, Wire};

/// Swaps bytes within each 32-bit half of a 64-bit word independently.
///
/// This function performs byte swapping on the high and low 32-bit halves
/// of a 64-bit word in parallel. Each half has its byte order reversed
/// independently, without affecting the other half.
///
/// # Algorithm
///
/// 1. **Pass 1**: Swap the two 16-bit halves within each 32-bit half via `rotr32(x, 16)`.
/// 2. **Pass 2**: Swap adjacent bytes within each 16-bit unit in a single `fax` gate:
///    - Mask: `0x00FF_00FF_00FF_00FF`
///    - Operation: `(((t >> 8) ^ (t << 8)) & mask) ^ (t << 8)`
///    - Even bytes select `t >> 8` (the odd byte above them) and odd bytes select `t << 8` (the
///      even byte below them), so bits never cross the 32-bit half boundary.
///
/// # Cost
///
/// * 1 AND constraint (the fused AND-XOR in Pass 2)
/// * 0 IMUL / BMUL constraints
/// * Shifts fold into constraint operands for free, and returning the `fax` output wire directly
///   leaves both lowered shift slots available to downstream consumers.
///
/// # Arguments
/// * `builder` - The circuit builder to add constraints to
/// * `input` - Wire containing the 64-bit value to process
///
/// # Returns
/// * Wire containing the result with bytes swapped within each 32-bit half
///
/// # Example
/// Input:  `0x0123456789ABCDEF` (bytes: 01 23 45 67 | 89 AB CD EF)
/// Output: `0x67452301EFCDAB89` (bytes: 67 45 23 01 | EF CD AB 89)
pub fn swap_bytes_32(builder: &CircuitBuilder, input: Wire) -> Wire {
	let mask_00ff = builder.add_constant_64(0x00FF_00FF_00FF_00FF);

	// Pass 1: Swap the two 16-bit halves within each 32-bit lane.
	let swapped_16 = builder.rotr32(input, 16);

	// Pass 2: Swap adjacent bytes within each 16-bit unit using a single masked mux:
	// out = (((t >> 8) ^ (t << 8)) & 0x00FF00FF00FF00FF) ^ (t << 8)
	// Even bytes select `t >> 8` and odd bytes select `t << 8`, so bits never bleed across halves.
	let shr_8 = builder.shr(swapped_16, 8);
	let shl_8 = builder.shl(swapped_16, 8);
	builder.fax(builder.bxor(shr_8, shl_8), mask_00ff, shl_8)
}

/// Reverses the byte order of a 64-bit word.
///
/// This function swaps the bytes of the input word, converting between
/// little-endian and big-endian representations. It implements the same
/// operation as the Rust standard library's `u64::swap_bytes()`.
///
/// # Algorithm
///
/// The implementation is decomposed into two steps:
/// 1. Swap bytes within each 32-bit half independently using `swap_bytes_32`
/// 2. Rotate the entire word by 32 bits to swap the halves
///
/// # Arguments
/// * `builder` - The circuit builder to add constraints to
/// * `input` - Wire containing the 64-bit value to swap bytes of
///
/// # Returns
/// * Wire containing the byte-swapped result
///
/// # Cost Analysis
/// * Uses `swap_bytes_32`: 1 AND constraint (one `fax` gate plus shifts and an XOR)
/// * Plus 1 64-bit rotation by 32 bits (`rotl`)
/// * Total: 1 AND constraint; shifts fold into constraint operands for free
///
/// # Example
///
/// ```
/// use binius_circuits::bytes::swap_bytes;
/// use binius_core::word::Word;
/// use binius_frontend::CircuitBuilder;
///
/// // Build circuit
/// let builder = CircuitBuilder::new();
/// let input = builder.add_witness();
/// let output = builder.add_witness();
/// let swapped = swap_bytes(&builder, input);
/// builder.assert_eq("swap_bytes_result", swapped, output);
/// let circuit = builder.build();
///
/// // Fill witness
/// let mut w = circuit.new_witness_filler();
/// w[input] = Word(0x0123456789ABCDEF);
/// w[output] = Word(0xEFCDAB8967452301); // Bytes reversed
///
/// // Verify
/// circuit.populate_wire_witness(&mut w).unwrap();
/// circuit
///     .constraint_system()
///     .verify(&w.into_value_vec())
///     .unwrap();
/// ```
pub fn swap_bytes(builder: &CircuitBuilder, input: Wire) -> Wire {
	// Step 1: Swap bytes within each 32-bit half independently
	let swapped_halves = swap_bytes_32(builder, input);

	// Step 2: Rotate by 32 bits to swap the two halves
	// This completes the full byte reversal
	builder.rotl(swapped_halves, 32)
}

#[cfg(test)]
mod tests {
	use binius_core::word::Word;
	use binius_frontend::CircuitStat;
	use proptest::prelude::*;

	use super::*;
	use crate::util::clear_high_bits;

	#[test]
	fn test_swap_bytes_32_constraint_count() {
		let builder = CircuitBuilder::new();
		let input = builder.add_inout();
		let output = builder.add_inout();
		let swapped = swap_bytes_32(&builder, input);
		builder.assert_eq("out", swapped, output);
		let stat = CircuitStat::collect(&builder.build());

		assert_eq!(stat.n_and_constraints, 1);
		assert_eq!(stat.n_zero_constraints, 1);
		assert_eq!(stat.n_imul_constraints, 0);
		assert_eq!(stat.n_bmul_constraints, 0);
	}

	#[test]
	fn test_swap_bytes_constraint_count() {
		let builder = CircuitBuilder::new();
		let input = builder.add_inout();
		let output = builder.add_inout();
		let swapped = swap_bytes(&builder, input);
		builder.assert_eq("out", swapped, output);
		let stat = CircuitStat::collect(&builder.build());

		assert_eq!(stat.n_and_constraints, 1);
		assert_eq!(stat.n_zero_constraints, 1);
		assert_eq!(stat.n_imul_constraints, 0);
		assert_eq!(stat.n_bmul_constraints, 0);
	}

	#[test]
	fn test_swap_bytes_32_split_leaves_shift_budget_for_clear_high_bits() {
		// Splitting a byte-swapped word into its two 32-bit halves (as SHA-256, Merkle, and
		// Sha256Challenger do) must not force an extra Zero constraint.
		let builder = CircuitBuilder::new();
		let input = builder.add_inout();
		let lo_out = builder.add_inout();
		let hi_out = builder.add_inout();
		let swapped = swap_bytes_32(&builder, input);
		builder.assert_eq("lo", clear_high_bits(&builder, swapped, 32), lo_out);
		builder.assert_eq("hi", builder.shr(swapped, 32), hi_out);
		let stat = CircuitStat::collect(&builder.build());

		assert_eq!(stat.n_and_constraints, 1);
		assert_eq!(stat.n_zero_constraints, 2);
		assert_eq!(stat.n_imul_constraints, 0);
		assert_eq!(stat.n_bmul_constraints, 0);
	}

	#[test]
	fn test_swap_bytes_edge_cases() {
		let cases = [
			0x0000_0000_0000_0000u64,
			0xFFFF_FFFF_FFFF_FFFF,
			0x0123_4567_89AB_CDEF,
			// Lane-boundary single-byte patterns verifying zero bleed between 32-bit halves.
			0x0000_0000_FF00_0000,
			0x0000_00FF_0000_0000,
			0xFF00_0000_0000_0000,
			0x0000_0000_0000_00FF,
		];

		for val in cases {
			test_swap_bytes_helper(val, val.swap_bytes());
			let lo = (val as u32).swap_bytes() as u64;
			let hi = ((val >> 32) as u32).swap_bytes() as u64;
			test_swap_bytes_32_helper(val, (hi << 32) | lo);
		}
	}

	/// Helper function to test swap_bytes circuit with given input and expected output
	fn test_swap_bytes_helper(input_val: u64, expected: u64) {
		let builder = CircuitBuilder::new();
		let input = builder.add_witness();
		let output = builder.add_witness();
		let swapped = swap_bytes(&builder, input);
		builder.assert_eq("swap_bytes_result", swapped, output);
		let circuit = builder.build();

		let mut w = circuit.new_witness_filler();
		w[input] = Word(input_val);
		w[output] = Word(expected);

		circuit.populate_wire_witness(&mut w).unwrap();
		circuit
			.constraint_system()
			.verify(&w.into_value_vec())
			.unwrap();
	}

	/// Helper function to test swap_bytes_32 circuit with given input and expected output
	fn test_swap_bytes_32_helper(input_val: u64, expected: u64) {
		let builder = CircuitBuilder::new();
		let input = builder.add_witness();
		let output = builder.add_witness();
		let swapped = swap_bytes_32(&builder, input);
		builder.assert_eq("swap_bytes_32_result", swapped, output);
		let circuit = builder.build();

		let mut w = circuit.new_witness_filler();
		w[input] = Word(input_val);
		w[output] = Word(expected);

		circuit.populate_wire_witness(&mut w).unwrap();
		circuit
			.constraint_system()
			.verify(&w.into_value_vec())
			.unwrap();
	}

	proptest! {
		#[test]
		fn test_swap_bytes_random(input_val: u64) {
			let expected = input_val.swap_bytes();
			test_swap_bytes_helper(input_val, expected);
		}

		#[test]
		fn test_swap_bytes_32_random(input_val: u64) {
			// For each 32-bit half, swap its bytes
			let lo = (input_val & 0xFFFFFFFF) as u32;
			let hi = ((input_val >> 32) & 0xFFFFFFFF) as u32;
			let swapped_lo = lo.swap_bytes() as u64;
			let swapped_hi = (hi.swap_bytes() as u64) << 32;
			let expected = swapped_hi | swapped_lo;
			test_swap_bytes_32_helper(input_val, expected);
		}
	}
}

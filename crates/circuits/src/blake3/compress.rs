// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers
//! BLAKE3 compression primitive.
//!
//! A BLAKE3 block is 64 bytes (16 × 32-bit words). The compression function mixes an
//! 8-word chaining value with a 16-word message block, a 64-bit block counter, a byte
//! count, and a flags word, producing an updated 8-word chaining value.
//!
//! The structure mirrors the [reference implementation] from the BLAKE3 crate.
//!
//! Every gadget here fills both 32-bit lanes of a word. Where two compressions are available they
//! run side by side, one per lane ([`blake3_compress_2x`], [`blake3_compress_2x_seq`]); a lone
//! compression splits its own round sequence across the lanes instead ([`blake3_compress`]).
//!
//! [reference implementation]: https://github.com/BLAKE3-team/BLAKE3/blob/master/src/portable.rs

use std::{array, iter};

use binius_core::word::Word;
use binius_frontend::{ChipGadget, CircuitBuilder, Hint, Wire};

use super::{IV, MSG_SCHEDULE};
use crate::util::clear_high_bits;

/// Rounds [`blake3_compress`] runs in the high lane, the first half of the split.
const HIGH_LANE_ROUNDS: usize = 3;

/// Rounds [`blake3_compress`] runs in the low lane, the second half of the split.
///
/// The longer half, so it also counts the packed rounds: 8 lane-rounds are evaluated for 7 real
/// ones, and the high lane spends the last of them idle.
const LOW_LANE_ROUNDS: usize = 7 - HIGH_LANE_ROUNDS;

/// BLAKE3 compression function.
///
/// A single compression, evaluated as two lanes of one packed core: the round sequence is cut in
/// two and the halves run side by side rather than one after the other.
///
/// ```text
///     high lane (bits [32:64]):  round 0 -> round 1 -> round 2 -> (idle)
///     low  lane (bits  [0:32]):  round 3 -> round 4 -> round 5 -> round 6
/// ```
///
/// Both halves of the split want the same thing: the state after round 2, which is the low lane's
/// input and the high lane's output. That circular dependency is broken with a
/// `Blake3RoundSplitHint` that computes the state off-circuit and feeds it in, then constrains it
/// word-for-word against what the high lane really computed, so the hint cannot lie.
///
/// Four packed rounds replace seven single-lane ones. The high lane sits idle through the last of
/// them — 7 rounds do not divide evenly in two — and its result is discarded.
///
/// # Arguments
///
/// - `cv`: 8 chaining-value words (32-bit each, stored in the low 32 bits of each wire).
/// - `block`: 16 message words (32-bit each, low 32 bits of each wire, little-endian).
/// - `counter`: the 64-bit block counter. Low 32 bits are `t_low`, high 32 are `t_high`. The wire
///   may carry either a genuinely-64-bit counter (multi-chunk) or a 32-bit value with zero high
///   half (single-chunk).
/// - `block_len`: byte count for this block, 0..=64. 32-bit value in low 32 bits.
/// - `flags`: domain-separation flags. 32-bit value in low 32 bits.
///
/// # Preconditions
///
/// - Every 32-bit input holds its value in the low 32 bits; `counter` is a full 64-bit value.
/// - High halves need not be empty.
///   - A message word's high half is masked off.
///   - Every other input's is discarded by the shift that lifts it into the high lane.
///
/// # Returns
///
/// The updated 8-word chaining value in the low 32 bits of each word. The high 32 bits carry the
/// high lane's discarded round and are not cleared, so a caller that reads them must mask them off
/// — the same treatment a pair's first compression gets from [`blake3_compress_2x_seq`].
pub fn blake3_compress(
	builder: &CircuitBuilder,
	cv: [Wire; 8],
	block: [Wire; 16],
	counter: Wire,
	block_len: Wire,
	flags: Wire,
) -> [Wire; 8] {
	// The hint returns the *merged* initial state directly: each word packs the state after round
	// `HIGH_LANE_ROUNDS - 1` in the low 32 bits (the low lane's input) and the compression's own
	// initial state word in the high 32 bits (the high lane's input). Both halves are constrained
	// below, so the hint itself is untrusted.
	let mut hint_inputs = Vec::with_capacity(27);
	hint_inputs.extend_from_slice(&cv);
	hint_inputs.extend_from_slice(&block);
	hint_inputs.push(counter);
	hint_inputs.push(block_len);
	hint_inputs.push(flags);
	let merged = builder.call_hint(Blake3RoundSplitHint, &[], &hint_inputs);
	let mut v: [Wire; 16] = array::from_fn(|i| merged[i]);

	// The compression's own initial state, each word already shifted up into the high lane. This is
	// what the hinted state is checked against, and the shift is why a dirty high half on an input
	// wire is harmless: it is shifted out rather than masked off.
	let up = |w: Wire| builder.shl(w, 32);
	let iv_up = |i: usize| builder.add_constant(Word((IV[i] as u64) << 32));
	// `t_high` is the counter's high half, which already sits where the high lane wants it. Two
	// shifts keep it a linear definition, where masking it out would cost an AND constraint.
	let counter_high = builder.shl(builder.shr(counter, 32), 32);
	let init_up: [Wire; 16] = [
		up(cv[0]),
		up(cv[1]),
		up(cv[2]),
		up(cv[3]),
		up(cv[4]),
		up(cv[5]),
		up(cv[6]),
		up(cv[7]),
		iv_up(0),
		iv_up(1),
		iv_up(2),
		iv_up(3),
		// `t_low` needs no masking: shifting up keeps the counter's low half and drops its high
		// one.
		up(counter),
		counter_high,
		up(block_len),
		up(flags),
	];

	// Both lanes read the same message, under different round schedules, so each word is prepared
	// once for each lane rather than once per round. Only the low lane's copy needs masking; the
	// high lane's is a shift, which cleans itself.
	let msg_low: [Wire; 16] = array::from_fn(|i| clear_high_bits(builder, block[i], 32));
	let msg_high: [Wire; 16] = array::from_fn(|i| up(block[i]));

	for step in 0..LOW_LANE_ROUNDS {
		// The high lane is `HIGH_LANE_ROUNDS` rounds behind the low one, so a step applies two
		// different rounds of the schedule at once. The high lane's last step runs past round 6 and
		// is the discarded one.
		let high_schedule = MSG_SCHEDULE[step];
		let low_schedule = MSG_SCHEDULE[step + HIGH_LANE_ROUNDS];
		let msg: [Wire; 16] =
			array::from_fn(|k| builder.bxor(msg_low[low_schedule[k]], msg_high[high_schedule[k]]));
		round(builder, &mut v, &msg);

		// The high lane has now produced the state the low lane started from. Bind the hint to it,
		// one 64-bit equality per state word — a single equality pins both lanes, since the two
		// halves never overlap.
		//
		//     hinted word:  [ high lane = initial state | low lane = state after round 2 ]
		//                            must equal                    must equal
		//                     initial state << 32          ^      high lane >> 32
		//
		// The high lane is pinned to the caller's own inputs, and the low lane to the state the
		// high lane provably reached from them, which together leave the hint no freedom.
		if step + 1 == HIGH_LANE_ROUNDS {
			for (hinted, (init, split)) in iter::zip(&merged, iter::zip(init_up, v)) {
				let expected = builder.bxor(init, builder.shr(split, 32));
				builder.assert_eq("blake3_compress.split_state", *hinted, expected);
			}
		}
	}

	// The result is the low lane's. The high lane's is the round the split discards, and is left
	// where it is rather than masked off, as `blake3_chunk` leaves a pair's first compression.
	array::from_fn(|i| builder.bxor(v[i], v[i + 8]))
}

/// BLAKE3 compression function running two independent compressions in parallel.
///
/// Each 64-bit input wire packs two 32-bit lanes: bits `[0:32]` hold the lane-0 word,
/// bits `[32:64]` hold the lane-1 word. This matches the lane layout expected by the
/// parallel-halves [`iadd_32`](CircuitBuilder::iadd_32) and
/// [`rotr32`](CircuitBuilder::rotr32) gates, so the 7-round core runs both
/// compressions at the gate cost of a single one.
///
/// The 64-bit block counter is split by the caller into low and high 32-bit halves:
/// `counter_lo` packs each lane's `t_low`, `counter_hi` packs each lane's `t_high`.
///
/// # Arguments
///
/// All wires follow the packing convention above.
///
/// - `cv`: 8 chaining-value words (per lane).
/// - `block`: 16 message words (per lane).
/// - `counter_lo`: low 32 bits of each lane's block counter.
/// - `counter_hi`: high 32 bits of each lane's block counter.
/// - `block_len`: byte count (0..=64) per lane.
/// - `flags`: domain-separation flags per lane.
///
/// # Returns
///
/// The updated 8-word chaining value, with each word packing both lanes.
///
/// # Chips
///
/// This is a [`ChipGadget`]. A circuit that calls
/// [`register_chip`](CircuitBuilder::register_chip) with [`Blake3Compress2x`] before building
/// turns every compression under it into a chip call, including the ones
/// [`blake3_compress_2x_seq`] and the chunk and tree gadgets reach.
pub fn blake3_compress_2x(
	builder: &CircuitBuilder,
	cv: [Wire; 8],
	block: [Wire; 16],
	counter_lo: Wire,
	counter_hi: Wire,
	block_len: Wire,
	flags: Wire,
) -> [Wire; 8] {
	let inputs = cv
		.into_iter()
		.chain(block)
		.chain([counter_lo, counter_hi, block_len, flags])
		.collect::<Vec<_>>();

	let outputs = builder.build_gadget(Blake3Compress2x, &[], &inputs);
	array::from_fn(|i| outputs[i])
}

/// [`blake3_compress_2x`] as a gadget, so that a circuit can make it a chip.
///
/// Its interface is the flat 28 input words `cv[0..8]`, `block[0..16]`, `counter_lo`,
/// `counter_hi`, `block_len`, `flags`, and the 8 output chaining-value words, all packing two
/// lanes as [`blake3_compress_2x`] documents.
pub struct Blake3Compress2x;

impl Hint for Blake3Compress2x {
	const NAME: &'static str = "binius.blake3_compress_2x";

	fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
		(28, 8)
	}

	fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
		// Each lane is a 32-bit half of every input word, and the halves never interact: the
		// core's adds and rotates are 32-bit and its exclusive-ors are bitwise. So a lane is the
		// reference compression of its own halves.
		let compress_lane = |i: usize| {
			let lane = |word: Word| (word.as_u64() >> (32 * i)) as u32;
			let cv: [u32; 8] = array::from_fn(|j| lane(inputs[j]));
			let block: [u32; 16] = array::from_fn(|j| lane(inputs[8 + j]));
			let counter = lane(inputs[24]) as u64 | ((lane(inputs[25]) as u64) << 32);
			ref_compress(&cv, &block, counter, lane(inputs[26]), lane(inputs[27]))
		};

		let (lane_0, lane_1) = (compress_lane(0), compress_lane(1));
		for (slot, (low, high)) in iter::zip(outputs, iter::zip(lane_0, lane_1)) {
			*slot = Word(low as u64 | ((high as u64) << 32));
		}
	}
}

impl ChipGadget for Blake3Compress2x {
	fn build(&self, builder: &CircuitBuilder, _dimensions: &[usize], inputs: &[Wire]) -> Vec<Wire> {
		let cv: [Wire; 8] = array::from_fn(|i| inputs[i]);
		let block: [Wire; 16] = array::from_fn(|i| inputs[8 + i]);
		compress_2x_gates(builder, cv, block, inputs[24], inputs[25], inputs[26], inputs[27])
			.to_vec()
	}
}

/// [`blake3_compress_2x`] in gates, whatever the building circuit does with the gadget.
fn compress_2x_gates(
	builder: &CircuitBuilder,
	cv: [Wire; 8],
	block: [Wire; 16],
	counter_lo: Wire,
	counter_hi: Wire,
	block_len: Wire,
	flags: Wire,
) -> [Wire; 8] {
	// IV constants replicated into both 32-bit halves.
	let iv_2x = |i: usize| {
		let w = IV[i] as u64;
		builder.add_constant(Word(w | (w << 32)))
	};

	let v: [Wire; 16] = [
		cv[0],
		cv[1],
		cv[2],
		cv[3],
		cv[4],
		cv[5],
		cv[6],
		cv[7],
		iv_2x(0),
		iv_2x(1),
		iv_2x(2),
		iv_2x(3),
		counter_lo,
		counter_hi,
		block_len,
		flags,
	];

	compress_core(builder, v, block)
}

/// Shared body: 7 rounds of mixing followed by feed-forward.
///
/// Lane-agnostic: `g()` uses parallel-halves `iadd_32` / `rotr32` and bit-parallel
/// `bxor`, so the same core advances one or two independent compressions depending
/// on how the caller packed `v` and `block`.
fn compress_core(builder: &CircuitBuilder, mut v: [Wire; 16], block: [Wire; 16]) -> [Wire; 8] {
	for i in 0..7 {
		let schedule = MSG_SCHEDULE[i];
		round(builder, &mut v, &array::from_fn(|k| block[schedule[k]]));
	}
	array::from_fn(|i| builder.bxor(v[i], v[i + 8]))
}

/// BLAKE3 G mixing function.
#[allow(clippy::too_many_arguments)]
fn g(
	builder: &CircuitBuilder,
	v: &mut [Wire; 16],
	a: usize,
	b: usize,
	c: usize,
	d: usize,
	x: Wire,
	y: Wire,
) {
	v[a] = builder.iadd_32(builder.iadd_32(v[a], v[b]), x);
	v[d] = builder.rotr32(builder.bxor(v[d], v[a]), 16);
	v[c] = builder.iadd_32(v[c], v[d]);
	v[b] = builder.rotr32(builder.bxor(v[b], v[c]), 12);
	v[a] = builder.iadd_32(builder.iadd_32(v[a], v[b]), y);
	v[d] = builder.rotr32(builder.bxor(v[d], v[a]), 8);
	v[c] = builder.iadd_32(v[c], v[d]);
	v[b] = builder.rotr32(builder.bxor(v[b], v[c]), 7);
}

/// One BLAKE3 round: four column G's followed by four diagonal G's.
///
/// `msg` is the round's message words in schedule order, not the raw block: the two lanes of
/// [`blake3_compress`] run different rounds at once, so a round cannot pick its own schedule.
fn round(builder: &CircuitBuilder, state: &mut [Wire; 16], msg: &[Wire; 16]) {
	// Mix the columns.
	g(builder, state, 0, 4, 8, 12, msg[0], msg[1]);
	g(builder, state, 1, 5, 9, 13, msg[2], msg[3]);
	g(builder, state, 2, 6, 10, 14, msg[4], msg[5]);
	g(builder, state, 3, 7, 11, 15, msg[6], msg[7]);

	// Mix the diagonals.
	g(builder, state, 0, 5, 10, 15, msg[8], msg[9]);
	g(builder, state, 1, 6, 11, 12, msg[10], msg[11]);
	g(builder, state, 2, 7, 8, 13, msg[12], msg[13]);
	g(builder, state, 3, 4, 9, 14, msg[14], msg[15]);
}

/// Two sequential BLAKE3 compressions evaluated as the two lanes of [`blake3_compress_2x`].
///
/// Computes `C2 = compress(C1, block2, …)` where `C1 = compress(cv, block1, …)` — the output
/// chaining value of the first compression is the input chaining value of the second. Both
/// compressions share the single 7-round core of [`blake3_compress_2x`]: the first runs in the
/// high lane (bits `[32:64]`), the second in the low lane (bits `[0:32]`).
///
/// The data dependency — the second compression needs the first's *output* as its input — is
/// resolved with a `Blake3CompressHint` that precomputes `C1`'s output chaining value. That
/// value is fed into the low lane of the merged input chaining value (the second compression's
/// input) and constrained word-for-word against the first compression's in-circuit output (the
/// high lane of the result), so the hint cannot lie.
///
/// # Arguments
///
/// All wires carry 32-bit values in their low 32 bits, matching [`blake3_compress`].
///
/// - A wire feeding a lane's low half is masked here, not assumed clean.
/// - So a caller leaving the high 32 bits dirty cannot steer either compression.
///
/// - `cv`: input chaining value for the first compression (8 words).
/// - `blocks`: the two message blocks (`blocks[0]` for C1, `blocks[1]` for C2), 16 words each.
/// - `counter`: the 64-bit block counter, shared by both compressions. Sequential chaining only
///   happens within a single BLAKE3 chunk, where every block carries the chunk counter unchanged.
/// - `block_lens`: per-compression block lengths.
/// - `flags`: per-compression flags.
///
/// # Returns
///
/// The two output chaining values packed into 8 wires: the second compression's output in the
/// low 32 bits of each wire, the first compression's output in the high 32 bits.
pub fn blake3_compress_2x_seq(
	builder: &CircuitBuilder,
	cv: [Wire; 8],
	blocks: [[Wire; 16]; 2],
	counter: Wire,
	block_lens: [Wire; 2],
	flags: [Wire; 2],
) -> [Wire; 8] {
	// The hint returns the *merged* input chaining value directly: each word packs the first
	// compression's output in the low 32 bits (the second compression's input lane) and the first
	// compression's input `cv` word in the high 32 bits (the first compression's input lane). Both
	// halves are constrained below, so the hint itself is untrusted.
	let mut hint_inputs = Vec::with_capacity(27);
	hint_inputs.extend_from_slice(&cv);
	hint_inputs.extend_from_slice(&blocks[0]);
	hint_inputs.push(counter);
	hint_inputs.push(block_lens[0]);
	hint_inputs.push(flags[0]);
	let merged_cv_vec = builder.call_hint(Blake3CompressHint, &[], &hint_inputs);
	let merged_cv: [Wire; 8] = array::from_fn(|i| merged_cv_vec[i]);

	// Pack two lane values into one wire: low 32 bits = lane 0 (C2), high 32 bits = lane 1 (C1).
	// `shl` clears the high operand's upper bits; the low operand is cleared explicitly at each
	// call site, since block/scalar inputs are not guaranteed to be zero-extended to 64 bits.
	let pack = |lo: Wire, hi: Wire| builder.bxor(lo, builder.shl(hi, 32));
	let clear = |w: Wire| clear_high_bits(builder, w, 32);

	let merged_block: [Wire; 16] = array::from_fn(|i| pack(clear(blocks[1][i]), blocks[0][i]));

	// Both compressions share the same block counter. Sequential chaining (C2 takes C1's output
	// as its input chaining value) only occurs within a single BLAKE3 chunk, and every block in a
	// chunk carries the chunk counter unchanged.
	let counter_lo = clear(counter);
	let counter_hi = builder.shr(counter, 32);
	let merged_counter_lo = pack(counter_lo, counter_lo);
	let merged_counter_hi = pack(counter_hi, counter_hi);
	let merged_block_len = pack(clear(block_lens[1]), block_lens[0]);
	let merged_flags = pack(clear(flags[1]), flags[0]);

	let out = blake3_compress_2x(
		builder,
		merged_cv,
		merged_block,
		merged_counter_lo,
		merged_counter_hi,
		merged_block_len,
		merged_flags,
	);

	// Bind the hinted chaining value, one 64-bit equality per word.
	// A single equality pins both lanes, since the two halves never overlap.
	//
	//     bits 32..64 <- the first compression's declared input, shifted up
	//     bits  0..32 <- the first compression's in-circuit output, shifted down
	//
	//     hinted word:  [ high lane = input cv | low lane = C1 output ]
	//                          must equal              must equal
	//                     input cv << 32     ^     result >> 32
	//
	// Consequences, which together leave the hint no freedom:
	// - The high lane provably compresses the caller's own chaining value.
	// - The low lane provably chains from what the first compression really produced.
	//
	// Each side is one shift of a committed word, so no masking is needed:
	// - Shifting up discards the input's own high bits.
	// - Shifting down discards the result's low bits.
	for (merged, (cv_word, out_word)) in iter::zip(merged_cv, iter::zip(cv, out)) {
		let expected = builder.bxor(builder.shl(cv_word, 32), builder.shr(out_word, 32));
		builder.assert_eq("blake3_compress_2x_seq.merged_cv", merged, expected);
	}

	out
}

/// Custom hint computing the merged initial state for [`blake3_compress`].
///
/// Runs the compression's first `HIGH_LANE_ROUNDS` rounds off-circuit and packs the state they
/// reach so the output can be fed directly as the two-lane initial state: the low 32 bits seed the
/// low lane, which picks the round sequence up from there, and the high 32 bits carry the
/// compression's own initial state word. Both halves are re-derived in-circuit and constrained, so
/// the hint only needs to produce the honest result.
///
/// Input layout (27 words, value in the low 32 bits of each): `cv[0..8]`, `block[0..16]`,
/// `counter` (full 64 bits), `block_len`, `flags`. Output: 16 packed words where the low 32 bits
/// hold the state after round `HIGH_LANE_ROUNDS - 1` and the high 32 bits the initial state.
struct Blake3RoundSplitHint;

impl Hint for Blake3RoundSplitHint {
	const NAME: &'static str = "binius.blake3_compress_round_split";

	fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
		(27, 16)
	}

	fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
		let cv: [u32; 8] = array::from_fn(|i| inputs[i].as_u64() as u32);
		let block: [u32; 16] = array::from_fn(|i| inputs[8 + i].as_u64() as u32);
		let counter = inputs[24].as_u64();
		let block_len = inputs[25].as_u64() as u32;
		let flags = inputs[26].as_u64() as u32;

		let init = ref_init_state(&cv, counter, block_len, flags);
		let mut split = init;
		for i in 0..HIGH_LANE_ROUNDS {
			ref_round(&mut split, &block, i);
		}
		for (i, slot) in outputs.iter_mut().enumerate() {
			*slot = Word(split[i] as u64 | ((init[i] as u64) << 32));
		}
	}
}

/// Custom hint computing the merged input chaining value for [`blake3_compress_2x_seq`].
///
/// Runs the first compression off-circuit and packs its result so the output can be fed directly
/// as the two-lane input chaining value: the low 32 bits seed the second compression's input lane
/// with the first compression's output, the high 32 bits carry the first compression's input `cv`
/// word. Both halves are re-derived in-circuit and constrained, so the hint only needs to produce
/// the honest result.
///
/// Input layout (27 words, value in the low 32 bits of each): `cv[0..8]`, `block[0..16]`,
/// `counter` (full 64 bits), `block_len`, `flags`. Output: 8 packed words where the low 32 bits
/// hold the compression output chaining value and the high 32 bits hold the corresponding `cv`
/// input word.
struct Blake3CompressHint;

impl Hint for Blake3CompressHint {
	const NAME: &'static str = "binius.blake3_compress";

	fn shape(&self, _dimensions: &[usize]) -> (usize, usize) {
		(27, 8)
	}

	fn execute(&self, _dimensions: &[usize], inputs: &[Word], outputs: &mut [Word]) {
		let cv: [u32; 8] = array::from_fn(|i| inputs[i].as_u64() as u32);
		let block: [u32; 16] = array::from_fn(|i| inputs[8 + i].as_u64() as u32);
		let counter = inputs[24].as_u64();
		let block_len = inputs[25].as_u64() as u32;
		let flags = inputs[26].as_u64() as u32;

		let out = ref_compress(&cv, &block, counter, block_len, flags);
		for (i, slot) in outputs.iter_mut().enumerate() {
			*slot = Word(out[i] as u64 | ((cv[i] as u64) << 32));
		}
	}
}

// --- Pure-Rust reference implementation of BLAKE3 compression ------------------------
//
// Shared by [`Blake3CompressHint`] (prover-side witness generation) and the tests.

const fn ref_g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
	v[a] = v[a].wrapping_add(v[b]).wrapping_add(mx);
	v[d] = (v[d] ^ v[a]).rotate_right(16);
	v[c] = v[c].wrapping_add(v[d]);
	v[b] = (v[b] ^ v[c]).rotate_right(12);
	v[a] = v[a].wrapping_add(v[b]).wrapping_add(my);
	v[d] = (v[d] ^ v[a]).rotate_right(8);
	v[c] = v[c].wrapping_add(v[d]);
	v[b] = (v[b] ^ v[c]).rotate_right(7);
}

const fn ref_round(state: &mut [u32; 16], msg: &[u32; 16], round: usize) {
	let schedule = MSG_SCHEDULE[round];

	ref_g(state, 0, 4, 8, 12, msg[schedule[0]], msg[schedule[1]]);
	ref_g(state, 1, 5, 9, 13, msg[schedule[2]], msg[schedule[3]]);
	ref_g(state, 2, 6, 10, 14, msg[schedule[4]], msg[schedule[5]]);
	ref_g(state, 3, 7, 11, 15, msg[schedule[6]], msg[schedule[7]]);

	ref_g(state, 0, 5, 10, 15, msg[schedule[8]], msg[schedule[9]]);
	ref_g(state, 1, 6, 11, 12, msg[schedule[10]], msg[schedule[11]]);
	ref_g(state, 2, 7, 8, 13, msg[schedule[12]], msg[schedule[13]]);
	ref_g(state, 3, 4, 9, 14, msg[schedule[14]], msg[schedule[15]]);
}

/// The 16-word state a compression starts from, before any round runs.
const fn ref_init_state(cv: &[u32; 8], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
	[
		cv[0],
		cv[1],
		cv[2],
		cv[3],
		cv[4],
		cv[5],
		cv[6],
		cv[7],
		IV[0],
		IV[1],
		IV[2],
		IV[3],
		counter as u32,
		(counter >> 32) as u32,
		block_len,
		flags,
	]
}

/// Pure-Rust BLAKE3 compression, matching the in-circuit compression exactly.
///
/// - Exposed for callers that use a raw 2-to-1 compression as a tweakable hash.
/// - It reproduces the same value off-circuit for witness generation.
pub fn ref_compress(
	cv: &[u32; 8],
	block: &[u32; 16],
	counter: u64,
	block_len: u32,
	flags: u32,
) -> [u32; 8] {
	let mut v = ref_init_state(cv, counter, block_len, flags);
	for i in 0..7 {
		ref_round(&mut v, block, i);
	}
	array::from_fn(|i| v[i] ^ v[i + 8])
}

#[cfg(test)]
mod tests {
	use std::array;

	use binius_frontend::CircuitBuilder;
	use proptest::prelude::*;

	use super::*;
	use crate::blake3::{CHUNK_END, CHUNK_START, PARENT, ROOT};

	// --- Circuit-level tests --------------------------------------------------------

	/// Runs `blake3_compress_2x` in gates over its flat packed-word interface.
	fn run_compress_2x_words(inputs: [u64; 28]) -> [u64; 8] {
		let builder = CircuitBuilder::new();
		let wires: [Wire; 28] = array::from_fn(|_| builder.add_witness());
		let out = compress_2x_gates(
			&builder,
			array::from_fn(|i| wires[i]),
			array::from_fn(|i| wires[8 + i]),
			wires[24],
			wires[25],
			wires[26],
			wires[27],
		);
		for wire in out {
			builder.mark_inout(wire);
		}

		let circuit = builder.build();
		let mut w = circuit.new_witness_filler();
		for (wire, word) in iter::zip(wires, inputs) {
			w[wire] = Word(word);
		}
		circuit.populate_wire_witness(&mut w).unwrap();

		array::from_fn(|i| w[out[i]].as_u64())
	}

	/// Build a circuit that computes `blake3_compress` on witness inputs, populate the
	/// witness with the given values, and return the evaluated 8-word output.
	fn run_compress(
		cv: [u32; 8],
		block: [u32; 16],
		counter: u64,
		block_len: u32,
		flags: u32,
	) -> [u32; 8] {
		run_compress_with_dirt(cv, block, counter, block_len, flags, 0)
	}

	/// As [`run_compress`], with `dirt` OR'd into the high 32 bits of every 32-bit input wire.
	///
	/// Nothing range-constrains a wire that carries a 32-bit value, so a witness is free to set the
	/// half the gadget does not read.
	fn run_compress_with_dirt(
		cv: [u32; 8],
		block: [u32; 16],
		counter: u64,
		block_len: u32,
		flags: u32,
		dirt: u32,
	) -> [u32; 8] {
		let dirt = (dirt as u64) << 32;
		let builder = CircuitBuilder::new();
		let cv_wires: [Wire; 8] = array::from_fn(|_| builder.add_witness());
		let block_wires: [Wire; 16] = array::from_fn(|_| builder.add_witness());
		let counter_w = builder.add_witness();
		let block_len_w = builder.add_witness();
		let flags_w = builder.add_witness();

		// The gadget leaves the discarded lane in the high half of each word, so a caller reading a
		// whole word clears it first, as every real one does.
		let out = blake3_compress(&builder, cv_wires, block_wires, counter_w, block_len_w, flags_w);
		let out = out.map(|word| clear_high_bits(&builder, word, 32));
		let out_inout: [Wire; 8] = array::from_fn(|_| builder.add_inout());
		for i in 0..8 {
			builder.assert_eq("out_match", out[i], out_inout[i]);
		}

		let circuit = builder.build();
		let mut w = circuit.new_witness_filler();
		for i in 0..8 {
			w[cv_wires[i]] = Word(cv[i] as u64 | dirt);
		}
		for i in 0..16 {
			w[block_wires[i]] = Word(block[i] as u64 | dirt);
		}
		// The counter is a genuine 64-bit input, so it has no unused half to dirty.
		w[counter_w] = Word(counter);
		w[block_len_w] = Word(block_len as u64 | dirt);
		w[flags_w] = Word(flags as u64 | dirt);

		let expected = ref_compress(&cv, &block, counter, block_len, flags);
		for i in 0..8 {
			w[out_inout[i]] = Word(expected[i] as u64);
		}
		circuit.populate_wire_witness(&mut w).unwrap();
		array::from_fn(|i| w[out_inout[i]].0 as u32)
	}

	#[test]
	fn zero_block_chunk_start_end_root() {
		let cv = IV;
		let block = [0u32; 16];
		let flags = super::super::CHUNK_START | super::super::CHUNK_END | super::super::ROOT;
		let actual = run_compress(cv, block, 0, 0, flags);
		let expected = ref_compress(&cv, &block, 0, 0, flags);
		assert_eq!(actual, expected);
	}

	#[test]
	fn all_ones_block() {
		let cv = IV;
		let block = [0xFFFF_FFFFu32; 16];
		let actual = run_compress(cv, block, 0, 64, 0);
		let expected = ref_compress(&cv, &block, 0, 64, 0);
		assert_eq!(actual, expected);
	}

	#[test]
	fn nonzero_counter_splits_correctly() {
		let cv = IV;
		let block = array::from_fn(|i| i as u32 * 0x0101_0101);
		let counter: u64 = 0x0123_4567_89AB_CDEF;
		let actual = run_compress(cv, block, counter, 64, super::super::CHUNK_END);
		let expected = ref_compress(&cv, &block, counter, 64, super::super::CHUNK_END);
		assert_eq!(actual, expected);
	}

	#[test]
	fn nontrivial_cv() {
		let cv = [
			0xDEAD_BEEF,
			0xCAFE_BABE,
			0x1234_5678,
			0x9ABC_DEF0,
			0x0BAD_F00D,
			0xFEED_FACE,
			0x0123_4567,
			0x89AB_CDEF,
		];
		let block = array::from_fn(|i| (i as u32).wrapping_mul(0xDEAD_BEEFu32));
		let actual = run_compress(cv, block, 42, 32, super::super::CHUNK_START);
		let expected = ref_compress(&cv, &block, 42, 32, super::super::CHUNK_START);
		assert_eq!(actual, expected);
	}

	#[test]
	fn compress_ignores_dirty_input_high_halves() {
		// Invariant: the result is the compression of the low halves alone.
		//
		// The rounds now run in both halves of every word, so the half a 32-bit input does not use
		// is no longer inert padding — it is where half of the mixing happens. A witness that fills
		// it must not be able to steer the digest.
		let cv = [
			0xDEAD_BEEF,
			0xCAFE_BABE,
			0x1234_5678,
			0x9ABC_DEF0,
			0x0BAD_F00D,
			0xFEED_FACE,
			0x0123_4567,
			0x89AB_CDEF,
		];
		let block: [u32; 16] = array::from_fn(|i| (i as u32).wrapping_mul(0xDEAD_BEEFu32));
		let counter: u64 = 0x0123_4567_89AB_CDEF;
		let expected = ref_compress(&cv, &block, counter, 64, CHUNK_END);
		for dirt in [1, 0xFFFF_FFFF, 0x8000_0000] {
			let actual = run_compress_with_dirt(cv, block, counter, 64, CHUNK_END, dirt);
			assert_eq!(actual, expected, "dirt {dirt:#x} changed the result");
		}
	}

	// --- 2× SIMD tests -------------------------------------------------------------

	fn pack2x(lo: u32, hi: u32) -> u64 {
		(lo as u64) | ((hi as u64) << 32)
	}

	fn unpack2x(w: u64) -> (u32, u32) {
		(w as u32, (w >> 32) as u32)
	}

	/// Run `blake3_compress_2x` with two independent per-lane inputs and return the
	/// two per-lane 8-word outputs.
	fn run_compress_2x(
		cv: [[u32; 8]; 2],
		block: [[u32; 16]; 2],
		counter: [u64; 2],
		block_len: [u32; 2],
		flags: [u32; 2],
	) -> [[u32; 8]; 2] {
		let builder = CircuitBuilder::new();
		let cv_wires: [Wire; 8] = array::from_fn(|_| builder.add_witness());
		let block_wires: [Wire; 16] = array::from_fn(|_| builder.add_witness());
		let counter_lo_w = builder.add_witness();
		let counter_hi_w = builder.add_witness();
		let block_len_w = builder.add_witness();
		let flags_w = builder.add_witness();

		let out = blake3_compress_2x(
			&builder,
			cv_wires,
			block_wires,
			counter_lo_w,
			counter_hi_w,
			block_len_w,
			flags_w,
		);
		let out_inout: [Wire; 8] = array::from_fn(|_| builder.add_inout());
		for i in 0..8 {
			builder.assert_eq("out_match_2x", out[i], out_inout[i]);
		}

		let circuit = builder.build();
		let mut w = circuit.new_witness_filler();
		for i in 0..8 {
			w[cv_wires[i]] = Word(pack2x(cv[0][i], cv[1][i]));
		}
		for i in 0..16 {
			w[block_wires[i]] = Word(pack2x(block[0][i], block[1][i]));
		}
		w[counter_lo_w] = Word(pack2x(counter[0] as u32, counter[1] as u32));
		w[counter_hi_w] = Word(pack2x((counter[0] >> 32) as u32, (counter[1] >> 32) as u32));
		w[block_len_w] = Word(pack2x(block_len[0], block_len[1]));
		w[flags_w] = Word(pack2x(flags[0], flags[1]));

		let exp0 = ref_compress(&cv[0], &block[0], counter[0], block_len[0], flags[0]);
		let exp1 = ref_compress(&cv[1], &block[1], counter[1], block_len[1], flags[1]);
		for i in 0..8 {
			w[out_inout[i]] = Word(pack2x(exp0[i], exp1[i]));
		}
		circuit.populate_wire_witness(&mut w).unwrap();

		let mut actual = [[0u32; 8]; 2];
		for i in 0..8 {
			let (lo, hi) = unpack2x(w[out_inout[i]].0);
			actual[0][i] = lo;
			actual[1][i] = hi;
		}
		actual
	}

	#[test]
	fn compress_2x_identical_lanes() {
		let cv = IV;
		let block = [0u32; 16];
		let flags = super::super::CHUNK_START | super::super::CHUNK_END | super::super::ROOT;
		let actual = run_compress_2x([cv, cv], [block, block], [0, 0], [0, 0], [flags, flags]);
		let expected = ref_compress(&cv, &block, 0, 0, flags);
		assert_eq!(actual[0], expected);
		assert_eq!(actual[1], expected);
	}

	#[test]
	fn compress_2x_distinct_lanes() {
		let cv0 = IV;
		let cv1 = [
			0xDEAD_BEEF,
			0xCAFE_BABE,
			0x1234_5678,
			0x9ABC_DEF0,
			0x0BAD_F00D,
			0xFEED_FACE,
			0x0123_4567,
			0x89AB_CDEF,
		];
		let block0: [u32; 16] = array::from_fn(|i| i as u32 * 0x0101_0101);
		let block1: [u32; 16] = array::from_fn(|i| (i as u32).wrapping_mul(0xDEAD_BEEFu32));

		let actual = run_compress_2x(
			[cv0, cv1],
			[block0, block1],
			[0, 42],
			[64, 32],
			[super::super::CHUNK_END, super::super::CHUNK_START],
		);
		let exp0 = ref_compress(&cv0, &block0, 0, 64, super::super::CHUNK_END);
		let exp1 = ref_compress(&cv1, &block1, 42, 32, super::super::CHUNK_START);
		assert_eq!(actual[0], exp0);
		assert_eq!(actual[1], exp1);
	}

	#[test]
	fn compress_2x_counter_across_32bit_boundary() {
		let cv = IV;
		let block: [u32; 16] = array::from_fn(|i| i as u32);
		let counter0: u64 = 0x0123_4567_89AB_CDEF;
		let counter1: u64 = 0;
		let actual = run_compress_2x(
			[cv, cv],
			[block, block],
			[counter0, counter1],
			[64, 64],
			[
				super::super::CHUNK_START | super::super::ROOT,
				super::super::CHUNK_END,
			],
		);
		let exp0 =
			ref_compress(&cv, &block, counter0, 64, super::super::CHUNK_START | super::super::ROOT);
		let exp1 = ref_compress(&cv, &block, counter1, 64, super::super::CHUNK_END);
		assert_eq!(actual[0], exp0);
		assert_eq!(actual[1], exp1);
	}

	// --- 2× sequential tests -------------------------------------------------------

	/// Run `blake3_compress_2x_seq` and return `(c2_out, c1_out)`: the second and first
	/// compression outputs, unpacked from the low and high lanes of the packed result.
	#[allow(clippy::too_many_arguments)]
	fn run_compress_2x_seq(
		cv: [u32; 8],
		block1: [u32; 16],
		block2: [u32; 16],
		counter: u64,
		block_len1: u32,
		flags1: u32,
		block_len2: u32,
		flags2: u32,
	) -> ([u32; 8], [u32; 8]) {
		let builder = CircuitBuilder::new();
		let cv_wires: [Wire; 8] = array::from_fn(|_| builder.add_witness());
		let block1_wires: [Wire; 16] = array::from_fn(|_| builder.add_witness());
		let block2_wires: [Wire; 16] = array::from_fn(|_| builder.add_witness());
		let counter_w = builder.add_witness();
		let block_len1_w = builder.add_witness();
		let flags1_w = builder.add_witness();
		let block_len2_w = builder.add_witness();
		let flags2_w = builder.add_witness();

		let out = blake3_compress_2x_seq(
			&builder,
			cv_wires,
			[block1_wires, block2_wires],
			counter_w,
			[block_len1_w, block_len2_w],
			[flags1_w, flags2_w],
		);
		let out_inout: [Wire; 8] = array::from_fn(|_| builder.add_inout());
		for i in 0..8 {
			builder.assert_eq("out_match_2x_seq", out[i], out_inout[i]);
		}

		let circuit = builder.build();
		let mut w = circuit.new_witness_filler();
		for i in 0..8 {
			w[cv_wires[i]] = Word(cv[i] as u64);
		}
		for i in 0..16 {
			w[block1_wires[i]] = Word(block1[i] as u64);
			w[block2_wires[i]] = Word(block2[i] as u64);
		}
		w[counter_w] = Word(counter);
		w[block_len1_w] = Word(block_len1 as u64);
		w[flags1_w] = Word(flags1 as u64);
		w[block_len2_w] = Word(block_len2 as u64);
		w[flags2_w] = Word(flags2 as u64);

		// Expected: the first compression feeds the second; both share the same counter.
		let c1 = ref_compress(&cv, &block1, counter, block_len1, flags1);
		let c2 = ref_compress(&c1, &block2, counter, block_len2, flags2);
		for i in 0..8 {
			w[out_inout[i]] = Word(pack2x(c2[i], c1[i]));
		}
		circuit.populate_wire_witness(&mut w).unwrap();

		let mut c2_out = [0u32; 8];
		let mut c1_out = [0u32; 8];
		for i in 0..8 {
			let (lo, hi) = unpack2x(w[out_inout[i]].0);
			c2_out[i] = lo;
			c1_out[i] = hi;
		}
		(c2_out, c1_out)
	}

	#[test]
	fn compress_2x_seq_chains_two_blocks() {
		let cv = IV;
		let block1 = [0u32; 16];
		let block2: [u32; 16] = array::from_fn(|i| i as u32);
		let (c2, c1) = run_compress_2x_seq(
			cv,
			block1,
			block2,
			0,
			64,
			super::super::CHUNK_START,
			64,
			super::super::CHUNK_END | super::super::ROOT,
		);
		let exp_c1 = ref_compress(&cv, &block1, 0, 64, super::super::CHUNK_START);
		let exp_c2 =
			ref_compress(&exp_c1, &block2, 0, 64, super::super::CHUNK_END | super::super::ROOT);
		assert_eq!(c1, exp_c1);
		assert_eq!(c2, exp_c2);
	}

	#[test]
	fn compress_2x_seq_distinct_params() {
		let cv = [
			0xDEAD_BEEF,
			0xCAFE_BABE,
			0x1234_5678,
			0x9ABC_DEF0,
			0x0BAD_F00D,
			0xFEED_FACE,
			0x0123_4567,
			0x89AB_CDEF,
		];
		let block1: [u32; 16] = array::from_fn(|i| (i as u32).wrapping_mul(0x0101_0101));
		let block2: [u32; 16] = array::from_fn(|i| (i as u32).wrapping_mul(0xDEAD_BEEFu32));
		// Distinct block lengths / flags per compression exercise the lane packing of every
		// parameter. The counter has a nonzero high half so both 32-bit halves are packed into
		// both lanes.
		let counter: u64 = 0x0000_0001_FFFF_FFFF;
		let (c2, c1) = run_compress_2x_seq(
			cv,
			block1,
			block2,
			counter,
			64,
			super::super::CHUNK_START,
			40,
			super::super::CHUNK_END,
		);
		let exp_c1 = ref_compress(&cv, &block1, counter, 64, super::super::CHUNK_START);
		let exp_c2 = ref_compress(&exp_c1, &block2, counter, 40, super::super::CHUNK_END);
		assert_eq!(c1, exp_c1);
		assert_eq!(c2, exp_c2);
	}

	// Spec known-answer vectors
	//
	// Traces from Appendix B of draft-aumasson-blake3-00, "The BLAKE3 Hashing Framework".
	// They pin the compression function against the specification text itself.
	// So they hold even if the reference crate and this circuit were wrong together.

	#[test]
	fn draft_b1_compression_matches_spec_trace() {
		// Fixture state: the 4-byte message "IETF", hashed unkeyed.
		//
		//     word 0     : 46 54 45 49 read little-endian -> 0x46544549
		//     words 1..16: zero, the 60 padding bytes
		let mut block = [0u32; 16];
		block[0] = 0x4654_4549;

		// The message is one block, which is therefore the whole chunk and the tree root.
		let flags = CHUNK_START | CHUNK_END | ROOT;
		assert_eq!(flags, 0x0b, "spec trace records flags 0b");

		// The length parameter counts application bytes only, so 4 rather than 64.
		let expected = [
			0x1ede_a283,
			0xabe6_f4e6,
			0x2489_6868,
			0xcfc0_4e8f,
			0x9470_c54c,
			0xff82_a646,
			0xd6b4_cbd1,
			0xe281_5116,
		];
		// Check the off-circuit reference first, then the compiled circuit against the same words.
		assert_eq!(ref_compress(&IV, &block, 0, 4, flags), expected);
		assert_eq!(run_compress(IV, block, 0, 4, flags), expected);
	}

	#[test]
	fn draft_b2_parent_compression_matches_spec_trace() {
		// Fixture state: the tree root of a two-chunk message.
		// A parent node's 64-byte block is its two children's chaining values, concatenated.
		//
		//     words 0..8 : left child's 32-byte chaining value
		//     words 8..16: right child's 32-byte chaining value
		let block = [
			0xc8d6_3b32,
			0xb1d9_fecb,
			0xdbf2_dac7,
			0x7fba_1e91,
			0xa71a_614b,
			0x022d_5eb6,
			0x43b8_8567,
			0x5fb9_8dbb,
			0x70dc_03d8,
			0xbe50_bb38,
			0x4a0f_7bf3,
			0xdb9d_008b,
			0xc02b_11fb,
			0xf2ae_5f91,
			0x4c20_d218,
			0x5f7d_b224,
		];
		// A parent node that is also the tree root, so it carries both flags.
		// A parent always uses counter 0 and a full 64-byte block length.
		let flags = PARENT | ROOT;
		assert_eq!(flags, 0x0c, "spec trace records flags 0c");
		let expected = [
			0x3828_9de7,
			0xd3cc_5a91,
			0xbab0_1bb2,
			0xf8ed_b576,
			0xd7d3_08dc,
			0x5bb6_0d8d,
			0x370f_3f71,
			0x46c3_58ec,
		];
		// Check the off-circuit reference first, then the compiled circuit against the same words.
		assert_eq!(ref_compress(&IV, &block, 0, 64, flags), expected);
		assert_eq!(run_compress(IV, block, 0, 64, flags), expected);
	}

	// Circuit-versus-reference properties

	/// A 32-bit word, weighted towards the values that stress carry propagation.
	///
	/// One case in four is drawn from the boundary set rather than uniformly.
	///
	/// - Zero and one exercise the shortest carry chains.
	/// - All-ones makes every position carry.
	/// - The lone top bit and the all-ones-below-it value straddle the lane boundary.
	fn word32() -> impl Strategy<Value = u32> {
		prop_oneof![
			3 => any::<u32>(),
			1 => prop_oneof![Just(0), Just(1), Just(u32::MAX), Just(1 << 31), Just(u32::MAX >> 1)],
		]
	}

	fn cv8() -> impl Strategy<Value = [u32; 8]> {
		prop::array::uniform8(word32())
	}

	fn block16() -> impl Strategy<Value = [u32; 16]> {
		prop::array::uniform16(word32())
	}

	proptest! {
		// Each case compiles and evaluates a whole compression circuit.
		// So the sample stays small and the boundary weighting above carries the coverage.
		#![proptest_config(ProptestConfig::with_cases(16))]

		#[test]
		fn compress_matches_reference(
			cv in cv8(), block in block16(), counter in any::<u64>(),
			block_len in 0u32..=64, flags in any::<u32>(),
		) {
			prop_assert_eq!(
				run_compress(cv, block, counter, block_len, flags),
				ref_compress(&cv, &block, counter, block_len, flags)
			);
		}

		#[test]
		fn compress_2x_lanes_are_independent(
			cv0 in cv8(), cv1 in cv8(), b0 in block16(), b1 in block16(),
			t0 in any::<u64>(), t1 in any::<u64>(),
			l0 in 0u32..=64, l1 in 0u32..=64, f0 in any::<u32>(), f1 in any::<u32>(),
		) {
			// Invariant: the two lanes share one core but must not leak into each other.
			// Every parameter differs per lane, so any carry or rotate crossing bit 32 shows up.
			let actual = run_compress_2x([cv0, cv1], [b0, b1], [t0, t1], [l0, l1], [f0, f1]);
			// Each lane is checked against a reference run of its own inputs alone.
			prop_assert_eq!(actual[0], ref_compress(&cv0, &b0, t0, l0, f0));
			prop_assert_eq!(actual[1], ref_compress(&cv1, &b1, t1, l1, f1));
		}

		// The chip path takes the outputs from `Blake3Compress2x::execute` and the chip recomputes
		// them from its gates, so the two have to agree on every word a circuit can reach them
		// with. Words drawn at random are lane pairs no caller would pass, which is the point:
		// nothing about the interface stops one.
		#[test]
		fn compress_2x_hint_matches_its_gates(words in prop::collection::vec(any::<u64>(), 28)) {
			let inputs: [u64; 28] = array::from_fn(|i| words[i]);

			let mut hinted = [Word::ZERO; 8];
			Blake3Compress2x.execute(&[], &inputs.map(Word), &mut hinted);

			prop_assert_eq!(hinted.map(|word| word.as_u64()), run_compress_2x_words(inputs));
		}

		#[test]
		fn compress_2x_seq_matches_two_chained_references(
			cv in cv8(), b1 in block16(), b2 in block16(), counter in any::<u64>(),
			l1 in 0u32..=64, l2 in 0u32..=64, f1 in any::<u32>(), f2 in any::<u32>(),
		) {
			// Invariant: the two lanes run one after the other, not side by side.
			// The second compression's input chaining value is the first one's output.
			//
			//     cv --block 1--> C1 --block 2--> C2
			//
			// The first output arrives through a hint, so this is what pins that hint honest.
			let (c2, c1) = run_compress_2x_seq(cv, b1, b2, counter, l1, f1, l2, f2);
			// The high lane must reproduce a plain compression of the caller's chaining value.
			let exp_c1 = ref_compress(&cv, &b1, counter, l1, f1);
			prop_assert_eq!(c1, exp_c1);
			// The low lane must then compress that result, not anything else.
			prop_assert_eq!(c2, ref_compress(&exp_c1, &b2, counter, l2, f2));
		}
	}
}

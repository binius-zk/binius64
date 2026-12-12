// Copyright 2026 The Binius Developers

//! Placement of each round's oracles inside the one oracle the round is committed as.
//!
//! # The ZK pad
//!
//! The query phase opens the codeword `Enc(M_r)` of every round oracle at up to `q =
//! n_test_queries` positions, one per test query. The mask `ω_r` interleaved with a
//! zero-knowledge round hides the folding phase, but not these symbols. Such a round therefore
//! also carries a ZK pad: coordinates outside every constituent's extent, which the prover fills
//! with uniform elements. The pad hides the opened symbols when, for every set of at most `q`
//! positions, the symbols restricted to the pad are linearly independent functionals.
//!
//! Where the pad sits decides whether that holds. The encoder reads entry `i` of an `ℓ`-variate
//! table as the coefficient of the novel basis polynomial `X_i`. It evaluates over a subspace `S`
//! that contains 0, at index 0. Every `X_c` with `c ≥ 2^k` vanishes on `U_k = span(β_0, …,
//! β_{k-1})`, so a symbol at a position in `U_k` reads only the entries `c < 2^k`. Those are the
//! first entries of the table, which are the first entries of the round's largest constituent. No
//! pad outside the extents reaches them.
//!
//! A zero-knowledge round is therefore committed reversed: entry `i` of its committed table is
//! `M_r[σ(i)]`, where [`zk_commit_index`] gives `σ`, which complements the bits of `i`. Coefficient
//! `c` of its codeword is then `M_r[2^ℓ - 1 - c]`. The pad is the top `q + 1` coordinates of
//! `M_r`, so it fills the coefficients `0..=q`, whose basis polynomials span the polynomials of
//! degree at most `q`. By interpolation, the pad's part of the symbols at any `q + 1` distinct
//! positions takes every value. So with the rest of `M_r` fixed, the symbols at a set `S` of at
//! most `q` positions are uniform, and the symbol at any `x` outside `S` stays uniform given
//! them. Repeated or lifted queries open fewer distinct positions, never more.
//!
//! The input tree hashes columns without salts, and an authentication path can reveal the
//! digest of an unopened sibling. In the single-round regression test, the non-pad entries
//! are fixed and the first fold-round opening exposes that sibling's blended symbol. With
//! only `q` pad coefficients, `q` distinct data evaluations determine the entire pad.
//! With several masked input rounds, the first fold-round oracle gives a weighted sum of
//! their blended symbols at the projected positions.
//!
//! The extra coordinate gives a hiding argument in either case. With independent uniform pads
//! and masks and a nonzero mask challenge, condition on *every* native blended word
//! `B_r = (1 - γ)·Enc(M_r) + γ·Enc(ω_r)`. Each mask makes its blend independent of the data.
//! After at most `q` distinct native openings the data symbol at another position `x` remains
//! uniform. Its mask symbol is fixed by that data symbol and `B_r[x]`, leaving `|F|` equally
//! likely pairs before the unopened digest is observed. Public rounds can be held fixed.
//!
//! The Merkle step must also account for the leaf hash omitting the position. Pairs for
//! distinct blended values lie on disjoint lines. Repeated blended values can put several
//! leaves on one line, and repeated hash inputs must receive consistent digests. These are
//! additional events to bound when adapting the position-tagged simulation in [Zo0k], Lemma B.2.
//!
//! The opening runs on the committed table and does not see the reversal, except where the
//! verifier evaluates a transparent: for a zero-knowledge round it does so at
//! [`zk_commit_point`] of the round's point.
//!
//! [Zo0k]: https://eprint.iacr.org/2026/391

use std::{cmp::Reverse, ops::Range};

use binius_field::FieldOps;
use binius_utils::checked_arithmetics::log2_ceil_usize;

use crate::channel::{OracleSchedule, OracleSpec};

/// How one round's oracles sit inside the round oracle `M_r` they are committed as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundLayout {
	/// The base-2 logarithm of the round oracle's length.
	pub log_len: usize,
	/// Whether the round oracle is masked, which it is if any constituent is.
	pub is_zk: bool,
	/// Per constituent, in arrival order, the block it occupies.
	///
	/// Constituent `i` of `2^ℓ_i` entries occupies `M_r[b_i · 2^ℓ_i .. (b_i + 1) · 2^ℓ_i]`, and
	/// only its first `len_i` entries carry content.
	pub block_offsets: Vec<usize>,
	/// The length of the ZK pad, which is the top `pad_len` coordinates of `M_r`.
	///
	/// It is `n_test_queries + 1` for a zero-knowledge round and zero for any other. See the
	/// [module documentation](self) for why the pad sits at the top and has that length.
	pub pad_len: usize,
}

impl RoundLayout {
	/// The spec of the round oracle itself.
	pub const fn spec(&self) -> OracleSpec {
		OracleSpec {
			len: 1 << self.log_len,
			is_zk: self.is_zk,
		}
	}

	/// The coordinates of `M_r` that make up the ZK pad.
	pub const fn pad(&self) -> Range<usize> {
		let len = 1 << self.log_len;
		len - self.pad_len..len
	}
}

/// Lays out every round of a schedule.
///
/// Constituents are placed in nonincreasing order of `ℓ_i`, each at the lowest multiple of `2^ℓ_i`
/// whose block avoids every extent already placed. An extent is the first `len_j` entries of a
/// placed block, so a constituent may nest in the slack above another's content:
///
/// ```text
/// [ private: 98332 of 2^17 | mask 2^9 | precommit 2^10 | unused | pad ]
///   0                        98816      99328            100352   2^17 - q - 1   2^17
/// ```
///
/// A zero-knowledge round reserves its top `q + 1` coordinates, for `q = n_test_queries`, as the
/// ZK pad. The round oracle is the least power of two holding every block with the pad above
/// every extent.
/// With every `len_i` a full power of two, the blocks lie end to end, and a zero-knowledge round
/// whose blocks fill a power of two grows to the next one to make room for its pad.
pub fn layout_rounds(schedule: &OracleSchedule, n_test_queries: usize) -> Vec<RoundLayout> {
	schedule
		.rounds()
		.map(|specs| layout_round(specs, n_test_queries))
		.collect()
}

/// The coordinate of `M_r` that entry `index` of a zero-knowledge round's committed table holds.
///
/// The map complements the low `log_len` bits of `index`, which reverses the order of the round.
/// It is its own inverse, so it also gives the entry that a coordinate is committed at. See the
/// [module documentation](self) for why a zero-knowledge round is committed reversed.
pub const fn zk_commit_index(index: usize, log_len: usize) -> usize {
	index ^ ((1 << log_len) - 1)
}

/// The point over `M_r` that corresponds to `point` over a zero-knowledge round's committed table.
///
/// For any table `T` over the round, let `T'` be `T` reversed the way the round is committed,
/// `T'[i] = T[zk_commit_index(i)]`. The multilinear extension of `T'` at `point` equals that of
/// `T` at `zk_commit_point(point)`, which is `(1 - point[0], …, 1 - point[ℓ-1])`: complementing a
/// bit of an index complements its coordinate.
pub fn zk_commit_point<E: FieldOps>(point: &[E]) -> Vec<E> {
	point
		.iter()
		.map(|coordinate| E::one() - coordinate)
		.collect()
}

fn layout_round(specs: &[OracleSpec], n_test_queries: usize) -> RoundLayout {
	let mut order = (0..specs.len()).collect::<Vec<_>>();
	order.sort_by_key(|&i| Reverse(specs[i].len));

	// Every placed extent as a half-open scalar range, kept sorted and disjoint.
	let mut extents = Vec::<Range<usize>>::with_capacity(specs.len());
	let mut block_offsets = vec![0; specs.len()];
	let mut end = 1;
	for i in order {
		let log_block = specs[i].log_msg_len();

		// Scan the extents in order for the lowest block that fits before the next one, hopping
		// past each extent that it would overlap.
		// Because the extents are sorted, the offset only moves forward, and the break index is
		// also where the new extent is inserted.
		let mut offset = 0;
		let mut pos = extents.len();
		for (j, extent) in extents.iter().enumerate() {
			if (offset + 1) << log_block <= extent.start {
				pos = j;
				break;
			}
			offset = extent.end.div_ceil(1 << log_block);
		}

		let start = offset << log_block;
		let extent = start..start + specs[i].len;
		extents.insert(pos, extent);
		end = end.max((offset + 1) << log_block);
		block_offsets[i] = offset;
	}

	// The pad is the top `pad_len` coordinates, so the round must reach `pad_len` past the highest
	// extent, which is the last one because the extents are sorted and disjoint.
	let is_zk = specs.iter().any(|spec| spec.is_zk);
	let pad_len = if is_zk { n_test_queries + 1 } else { 0 };
	let content_end = extents.last().map_or(0, |extent| extent.end);
	end = end.max(content_end + pad_len);

	RoundLayout {
		log_len: log2_ceil_usize(end),
		is_zk,
		block_offsets,
		pad_len,
	}
}

#[cfg(test)]
mod tests {
	use std::iter;

	use super::*;

	/// A query count small enough to keep the test shapes readable.
	const N_TEST_QUERIES: usize = 32;

	/// The pad a zero-knowledge round reserves for [`N_TEST_QUERIES`] queries.
	const PAD_LEN: usize = N_TEST_QUERIES + 1;

	fn layout(specs: &[OracleSpec]) -> RoundLayout {
		let schedule = OracleSchedule::from_rounds([specs.iter().copied()]);
		let mut layouts = layout_rounds(&schedule, N_TEST_QUERIES);
		assert_eq!(layouts.len(), 1);
		layouts.pop().unwrap()
	}

	#[test]
	fn spartan_shape_fits_one_round_of_its_largest_oracle() {
		// [precommit 2^10, private 2^17 holding 98332, mask 2^9]: the small two nest in the
		// private oracle's slack and the pad fits above them, so the round stays at 2^17 rather
		// than growing to 2^18.
		let layout = layout(&[
			OracleSpec::new_zk(1 << 10),
			OracleSpec::new_zk(98332),
			OracleSpec::new_zk(1 << 9),
		]);
		assert_eq!(layout.log_len, 17);
		assert!(layout.is_zk);
		assert_eq!(layout.block_offsets, [97, 0, 193]);
		assert_eq!(layout.pad(), (1 << 17) - PAD_LEN..1 << 17);
	}

	#[test]
	fn a_tenant_nests_in_another_tenants_slack() {
		// The 2^4 oracle holds 9 entries and sits in the 2^5 one's slack at 16. The 2^2 oracle
		// finds no room in the 2^5 one's slack, and nests in the 2^4 one's at 28. It alone is
		// masked, which masks the whole round. Its extent ends at 2^5, so the pad's 33 coordinates
		// above it grow the round to 2^7.
		let layout = layout(&[
			OracleSpec::new(15),
			OracleSpec::new(9),
			OracleSpec::new_zk(1 << 2),
		]);
		assert_eq!(layout.log_len, 7);
		assert!(layout.is_zk);
		assert_eq!(layout.block_offsets, [0, 1, 7]);
		assert_eq!(layout.pad(), 128 - PAD_LEN..128);
	}

	#[test]
	fn full_oracles_lie_end_to_end_and_grow_the_round() {
		// 2^2 + 2^4 + 2^2 = 24, so the round grows to 2^5 with the largest first.
		let layout = layout(&[
			OracleSpec::new(1 << 2),
			OracleSpec::new(1 << 4),
			OracleSpec::new(1 << 2),
		]);
		assert_eq!(layout.log_len, 5);
		assert!(!layout.is_zk);
		assert_eq!(layout.block_offsets, [4, 0, 5]);
	}

	#[test]
	fn oracles_sharing_a_log_length_are_placed_longest_first() {
		// Both oracles have log length 4, but the 16-entry one is longer, so it is placed first
		// despite coming second.
		let layout = layout(&[OracleSpec::new(9), OracleSpec::new(16)]);
		assert_eq!(layout.log_len, 5);
		assert_eq!(layout.block_offsets, [1, 0]);
	}

	#[test]
	fn a_lone_oracle_is_its_own_round() {
		let layout = layout(&[OracleSpec::new(5)]);
		assert_eq!(layout.spec(), OracleSpec::new(1 << 3));
		assert_eq!(layout.block_offsets, [0]);
	}

	#[test]
	fn a_non_zk_round_carries_no_pad() {
		let layout = layout(&[OracleSpec::new(1 << 10)]);
		assert_eq!(layout.log_len, 10);
		assert_eq!(layout.pad_len, 0);
		assert!(layout.pad().is_empty());
	}

	#[test]
	fn a_zk_round_with_slack_at_the_top_keeps_its_size() {
		let layout = layout(&[OracleSpec::new_zk(1024 - PAD_LEN)]);
		assert_eq!(layout.log_len, 10);
		assert_eq!(layout.pad(), 1024 - PAD_LEN..1024);
	}

	#[test]
	fn a_zk_round_without_slack_at_the_top_grows_for_its_pad() {
		// Exactly one slot per query fits, but the extra pad coordinate crosses the boundary.
		let layout = layout(&[OracleSpec::new_zk(1024 - N_TEST_QUERIES)]);
		assert_eq!(layout.log_len, 11);
		assert_eq!(layout.block_offsets, [0]);
		assert_eq!(layout.pad(), 2048 - PAD_LEN..2048);
	}

	#[test]
	fn the_pad_lies_above_every_extent() {
		let shapes: [&[OracleSpec]; 4] = [
			&[OracleSpec::new_zk(1 << 4)],
			&[OracleSpec::new_zk(1 << 5), OracleSpec::new(1 << 5)],
			&[
				OracleSpec::new_zk(40),
				OracleSpec::new(7),
				OracleSpec::new(1 << 3),
			],
			&[
				OracleSpec::new(100),
				OracleSpec::new_zk(1 << 6),
				OracleSpec::new(3),
			],
		];
		for specs in shapes {
			let layout = layout(specs);
			assert_eq!(layout.pad_len, N_TEST_QUERIES + 1);
			for (spec, &offset) in iter::zip(specs, &layout.block_offsets) {
				let start = offset << spec.log_msg_len();
				assert!(start + spec.len <= layout.pad().start, "{specs:?}");
			}
		}
	}

	#[test]
	fn zk_commit_index_complements_the_bits() {
		assert_eq!(zk_commit_index(0b001, 3), 0b110);
		assert_eq!(zk_commit_index(0b110, 3), 0b001);
		assert_eq!(zk_commit_index(0, 0), 0);
		for log_len in 0..8 {
			for index in 0..1 << log_len {
				assert_eq!(zk_commit_index(zk_commit_index(index, log_len), log_len), index);
			}
		}
	}

	#[test]
	fn the_reversal_puts_coordinate_c_from_the_top_on_coefficient_c() {
		// The encoder reads entry `i` of the committed table as the coefficient `i`.
		for log_len in 0..8 {
			for coordinate in 0..1 << log_len {
				let coefficient = zk_commit_index(coordinate, log_len);
				assert_eq!(coefficient, (1 << log_len) - 1 - coordinate);
			}
		}
	}
}

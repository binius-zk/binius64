// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! Contracting a word list along its word axis against an equality tensor.
//!
//! A `&[Word]` list is a matrix over GF(2): row `i` is word `i`, and column `b` is bit position
//! `b` across every word.
//!
//! ```text
//!     words[0]  b63 b62 ... b1 b0
//!     words[1]  b63 b62 ... b1 b0
//!       ...
//!     words[n]  b63 b62 ... b1 b0
//! ```
//!
//! [`WordAxisFolder`] contracts the word axis (the rows) against an equality tensor over the rows,
//! leaving one field element per bit position ([`FoldedWord`]). It uses the [Method of Four
//! Russians]: transpose each group of eight rows so one byte carries eight rows' bits at a single
//! column, then index a precomputed 256-entry subset-sum table per byte. Building the folder is
//! what costs, so a caller folding several lists against one point builds it once and reuses it.
//!
//! To contract the bit axis into one field element per word, see
//! [`binius_compute::Compute::fold_words`].
//!
//! [Method of Four Russians]: <https://en.wikipedia.org/wiki/Method_of_Four_Russians>

mod word_axis;

use binius_core::word::Word;
pub use word_axis::WordAxisFolder;

use crate::bit_matrix::WEIGHTS_PER_TABLE;

/// Number of words folded together within a single chunk.
///
/// One row-fold table covers one byte of a word, so a chunk spans every row those tables reach:
/// eight tables of eight rows each. That this equals the bit width of a word is arithmetic, not
/// definition.
const CHUNK_SIZE: usize = Word::BYTES * WEIGHTS_PER_TABLE;
/// Base-2 logarithm of the number of words folded together within a single chunk.
const LOG_CHUNK_SIZE: usize = CHUNK_SIZE.ilog2() as usize;
/// One 64-bit word with its bit axis expanded into full field elements.
///
/// Each bit position becomes one element, so the word is carried in oblong form.
pub type FoldedWord<F> = [F; Word::BITS];

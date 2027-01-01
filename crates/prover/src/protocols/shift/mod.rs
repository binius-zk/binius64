// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

pub(crate) mod batched;
mod claims;
mod key_collection;
// Exposed for `benches/shift_reduction.rs`.
pub mod monster;
mod outer;
pub mod phase_1;
pub mod phase_2;
mod prove;
mod segment_words;
mod shift_ind;

pub use claims::{OperandClaims, PreparedOperandClaims};
pub use key_collection::{DenseShiftEncoding, KeyCollection, KeySegment};
pub use phase_2::ShiftOutput;
pub use prove::prove;

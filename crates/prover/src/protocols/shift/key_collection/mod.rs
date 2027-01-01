// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! The prover's dense re-encoding of a constraint system's shift keys.

mod builder;
mod collection;
mod dense_shift_encoding;
mod key;
mod key_segment;

pub use collection::KeyCollection;
pub use dense_shift_encoding::DenseShiftEncoding;
pub use key_segment::KeySegment;

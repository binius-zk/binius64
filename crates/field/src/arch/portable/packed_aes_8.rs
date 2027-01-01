// Copyright 2024-2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

pub type AesWideMul1x<T> = crate::arch::portable::pairwise_table_arithmetic::AesLookupWideMul<T>;
pub type AesSquare1x<T> = crate::arch::BytewiseLookup<T>;
pub type AesInvert1x<T> = crate::arch::BytewiseLookup<T>;

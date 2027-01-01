// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! High-level proof verification for composite Binius64 constraint systems.
//!
//! A composite Binius64 system pairs a **main chip**, proven once against a public statement, with
//! zero or more **numbered chips**, each proven data-parallel over a power-of-two batch of
//! instances whose inout values are committed alongside the private witness. Every sub-proof runs
//! on one BaseFold channel and one Fiat-Shamir transcript, sharing a single combined FRI opening.
//!
//! Use [`Verifier`] / [`IOPVerifier`] for transparent proofs, or [`zk_config::ZKVerifier`] for
//! zero-knowledge proofs wrapped in Iron Spartan. Note that chip calls are not yet constrained in
//! the proof — see [`IOPVerifier`] for what a composite proof does and does not establish.
//!
//! # When to use this crate
//!
//! Use this crate when you have a composite constraint system and a proof, and need to verify that
//! the proof is valid. The verifier does not need access to the witness.
//!
//! # Key types
//!
//! - [`Verifier`] - Main transparent verification interface; call [`Verifier::setup`] with a
//!   composite constraint system, then [`Verifier::verify`] with public inputs and a transcript
//! - [`IOPVerifier`] - Core composite IOP verification logic, independent of the compilation
//!   strategy
//! - [`MainIOPVerifier`] - Main-chip IOP sub-verifier held by [`IOPVerifier::main`]
//! - [`ChipVerifier`] / [`ChipIOPVerifier`] - Standalone batched single-chip verification entry
//!   point (used for single-chip benchmarks and tests) and the chip sub-verifier held by
//!   [`IOPVerifier::chips`]
//! - [`zk_config::ZKVerifier`] - Zero-knowledge verifier wrapping [`IOPVerifier`] with Iron Spartan
//! - [`Error`] - Error type returned when proof verification fails
//!
//! # Design philosophy
//!
//! Verifier code is optimized for simplicity, security, and readability rather than
//! performance. It uses only scalar fields (not packed fields), avoids parallelization,
//! and prefers simple data structures.
//!
//! # Related crates
//!
//! - `binius_prover` - Proving counterpart
//! - `binius_core` - Constraint system definitions
//! - `binius_spartan_verifier` - Spartan-based verification (alternative backend and ZK wrapper)

#![warn(rustdoc::missing_crate_level_docs)]

mod chip;
mod commit;
pub mod config;
mod error;
mod main_chip;
pub mod protocols;
pub mod reduction;
pub mod ring_switch;
pub mod signature;
mod verify;
pub mod zk_config;

pub use binius_hash as hash;
pub use binius_iop::{fri, merkle_tree};
pub use binius_transcript as transcript;
pub use chip::{ChipIOPVerifier, ChipVerifier};
pub use commit::BatchCommitLayout;
pub use error::*;
pub use main_chip::MainIOPVerifier;
pub use verify::{IOPVerifier, SECURITY_BITS, Verifier};

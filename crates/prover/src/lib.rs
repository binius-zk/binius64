// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! High-level proof generation for composite Binius64 constraint systems.
//!
//! A composite Binius64 system pairs a **main chip**, proven once against a public statement, with
//! zero or more **numbered chips**, each proven data-parallel over a power-of-two batch of
//! instances whose inout values are committed alongside the private witness. Every sub-proof runs
//! on one BaseFold channel and one Fiat-Shamir transcript, sharing a single combined FRI opening.
//!
//! Use [`Prover`] / [`IOPProver`] for transparent proofs, or [`zk_config::ZKProver`] for
//! zero-knowledge proofs wrapped in Iron Spartan. Note that chip calls are not yet constrained in
//! the proof — see [`binius_verifier::IOPVerifier`] for what a composite proof does and does not
//! establish.
//!
//! # When to use this crate
//!
//! Use this crate when you have a compiled composite constraint system and witness and need to
//! generate a proof. For building circuits and compiling them to constraint systems, see
//! `binius_frontend`.
//!
//! # Key types
//!
//! - [`Prover`] - Main transparent proving interface; call [`Prover::setup`] with a
//!   [`binius_verifier::Verifier`], then [`Prover::prove`] with witness data and a transcript
//! - [`IOPProver`] - Core composite IOP proving logic, independent of the compilation strategy
//! - [`MainIOPProver`] - Main-chip IOP sub-prover held by [`IOPProver::main`]
//! - [`ChipProver`] / [`ChipIOPProver`] - Standalone batched single-chip proving entry point (used
//!   for single-chip benchmarks and tests) and the chip sub-prover held by [`IOPProver::chips`]
//! - [`zk_config::ZKProver`] - Zero-knowledge prover wrapping [`IOPProver`] with Iron Spartan
//! - [`KeyCollection`] / [`build_key_collections`] - Precomputed keys for shift reduction (can be
//!   serialized and passed to [`Prover::setup_with_key_collections`] for reuse)
//! - [`Error`] - Error type returned when proof generation fails
//!
//! # Related crates
//!
//! - `binius_verifier` - Verification counterpart
//! - `binius_frontend` - Circuit construction and compilation
//! - `binius_spartan_prover` - Spartan-based proving (alternative backend and ZK wrapper)

#![warn(rustdoc::missing_crate_level_docs)]

pub mod bit_matrix;
mod chip;
mod error;
pub mod fold_word;
mod main_chip;
pub mod protocols;
mod prove;
pub mod ring_switch;
#[cfg(test)]
mod test_utils;
pub mod zk_config;

pub use binius_field::arch::OptimalPackedB128;
pub use binius_hash as hash;
pub use binius_iop_prover::{fri, merkle_tree};
pub use chip::{ChipIOPProver, ChipProver, OperandColumns, commit_layout, pack_table};
pub use error::*;
pub use main_chip::MainIOPProver;
pub use protocols::shift::KeyCollection;
pub use prove::{IOPProver, Prover, build_key_collections};

/// Expands the equality-indicator tensor at `point` on `compute` and downloads it to the host.
pub(crate) fn tensor_expand_to_host<F, P, A>(
	compute: &binius_compute_fast::FastCompute<P, A>,
	point: &[F],
) -> Vec<F>
where
	F: binius_field::BinaryField,
	P: binius_field::PackedField<Scalar = F>,
	A: binius_alloc::Allocator,
{
	use binius_compute::{Column, Compute};

	compute.exec(compute.then(compute.tensor_expand(point), |v| compute.to_host(Column::Owned(v))))
}

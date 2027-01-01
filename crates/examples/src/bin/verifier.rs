// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! Verifies a proof read from disk against the M4 constraint system it was produced for.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result, bail};
use binius_core::constraint_system::{Proof, ValuesData, m4::ConstraintSystemM4};
use binius_examples::StdVerifier;
use binius_utils::serialization::DeserializeBytes;
use binius_verifier::{
	config::{ChallengerWithName, StdChallenger},
	transcript::VerifierTranscript,
};
use clap::Parser;

/// Verifier CLI: load M4 constraint system, public inout values, and proof, then verify.
#[derive(Debug, Parser)]
#[command(
	name = "verifier",
	about = "Verify a proof from an M4 constraint system, public inout values, and proof binary"
)]
struct Args {
	/// Path to the M4 constraint system binary
	#[arg(long = "cs-path")]
	cs_path: PathBuf,

	/// Path to the public inout values (ValuesData) binary
	#[arg(long = "pub-witness-path")]
	pub_witness_path: PathBuf,

	/// Path to the proof binary
	#[arg(long = "proof-path")]
	proof_path: PathBuf,

	/// Log of the inverse rate for the proof system (must match what was used for proving)
	#[arg(short = 'l', long = "log-inv-rate", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
	log_inv_rate: u32,
}

fn main() -> Result<()> {
	binius_examples::init_tracing();
	let args = Args::parse();

	// Read and deserialize constraint system
	let cs_bytes = fs::read(&args.cs_path).with_context(|| {
		format!("Failed to read constraint system from {}", args.cs_path.display())
	})?;
	let cs = ConstraintSystemM4::deserialize(cs_bytes.as_slice())
		.context("Failed to deserialize ConstraintSystemM4")?;

	// The constants come from the constraint system, not from this file.
	// So main's inout values are all the verifier reads here.
	let inout_bytes = fs::read(&args.pub_witness_path).with_context(|| {
		format!("Failed to read public inout values from {}", args.pub_witness_path.display())
	})?;
	let mut inout_slice = inout_bytes.as_slice();
	let inout = ValuesData::deserialize(&mut inout_slice)
		.context("Failed to deserialize inout ValuesData")?;
	if !inout_slice.is_empty() {
		bail!(
			"Unexpected trailing data ({} bytes) in '{}': expected a ValuesData file",
			inout_slice.len(),
			args.pub_witness_path.display()
		);
	}

	// Read and deserialize proof
	let proof_bytes = fs::read(&args.proof_path)
		.with_context(|| format!("Failed to read proof from {}", args.proof_path.display()))?;
	let proof =
		Proof::deserialize(proof_bytes.as_slice()).context("Failed to deserialize Proof")?;

	// Validate challenger type matches our verifier configuration
	let expected_challenger = StdChallenger::NAME;
	if proof.challenger_type() != expected_challenger {
		bail!(
			"Challenger type mismatch: expected '{}', found '{}'",
			expected_challenger,
			proof.challenger_type()
		);
	}

	// Set up the verifier
	let verifier =
		StdVerifier::setup(&cs, args.log_inv_rate as usize).context("Failed to setup verifier")?;

	// Create a verifier transcript from the serialized proof data
	let (data, _) = proof.into_owned();
	let mut verifier_transcript = VerifierTranscript::new(StdChallenger::default(), data);

	// Verify
	verifier
		.verify(&inout, &mut verifier_transcript)
		.context("Verification failed")?;
	verifier_transcript
		.finalize()
		.context("Transcript not fully consumed after verification")?;

	tracing::info!("Proof verified successfully");
	Ok(())
}

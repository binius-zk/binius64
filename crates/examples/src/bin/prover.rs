// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! Proves a composite M4 constraint system read from disk, writing the proof out as a file.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use binius_core::constraint_system::{
	Proof,
	m4::{ConstraintSystemM4, WitnessM4},
};
use binius_examples::setup;
use binius_hash::StdHashSuite;
use binius_utils::serialization::{DeserializeBytes, SerializeBytes};
use binius_verifier::{
	config::{ChallengerWithName, StdChallenger},
	transcript::ProverTranscript,
};
use clap::Parser;

/// Prover CLI: generate a proof from a serialized M4 constraint system and witness.
#[derive(Debug, Parser)]
#[command(
	name = "prover",
	about = "Generate and save a proof from an M4 constraint system and witness"
)]
struct Args {
	/// Path to the M4 constraint system binary
	#[arg(long = "cs-path")]
	cs_path: PathBuf,

	/// Path to the M4 witness binary
	#[arg(long = "witness-path")]
	witness_path: PathBuf,

	/// Path to write the proof binary
	#[arg(long = "proof-path")]
	proof_path: PathBuf,

	/// Log of the inverse rate for the proof system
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

	// Read and deserialize M4 witness
	let witness_bytes = fs::read(&args.witness_path)
		.with_context(|| format!("Failed to read witness from {}", args.witness_path.display()))?;
	let witness = WitnessM4::deserialize(witness_bytes.as_slice(), &cs)
		.context("Failed to deserialize WitnessM4")?;

	// Setup prover (verifier is not used here)
	let (_verifier, prover) = setup::<StdHashSuite>(&cs, args.log_inv_rate as usize, None)?;

	// Prove
	let mut prover_transcript = ProverTranscript::new(StdChallenger::default());
	prover
		.prove(&witness, &mut prover_transcript)
		.context("Proving failed")?;
	let transcript = prover_transcript.finalize();

	// Wrap into serializable Proof with a stable challenger type identifier.
	// NOTE: Avoid std::any::type_name for cross-platform stability; use a constant instead.
	let proof = Proof::owned(transcript, StdChallenger::NAME.to_string());

	// Serialize and save the proof
	if let Some(parent) = args.proof_path.parent()
		&& !parent.as_os_str().is_empty()
	{
		fs::create_dir_all(parent)
			.with_context(|| format!("Failed to create parent directory {}", parent.display()))?;
	}
	let mut buf = Vec::new();
	proof
		.serialize(&mut buf)
		.context("Failed to serialize proof")?;
	fs::write(&args.proof_path, &buf)
		.with_context(|| format!("Failed to write proof to {}", args.proof_path.display()))?;

	tracing::info!("Saved proof to {} ({} bytes)", args.proof_path.display(), buf.len());
	Ok(())
}

// Copyright 2026-2027 The Binius Developers
//! End-to-end check of the artifact files that carry a proving job between hosts.
//!
//! ```text
//!     circuit  -> cs.bin, witness.bin, inout.bin
//!     prover   -> proof.bin
//!     verifier -> accept or reject
//! ```
//!
//! Each step below runs the real binary.
//! So the files cross a process boundary, exactly as they would between two hosts.

use std::{
	fs,
	path::{Path, PathBuf},
	process::Command,
};

use binius_core::{
	constraint_system::{
		ValuesRef,
		m4::{ConstraintSystemM4, WitnessM4},
	},
	word::Word,
};
use binius_frontend::{CircuitBuilder, CircuitM4};
use binius_utils::serialization::SerializeBytes;

// Where each artifact of one proving job lives on disk.
struct Artifacts {
	// Composite M4 constraint system: main and chip constraints, constants, calls, and sizes.
	cs: PathBuf,
	// Public inout values of main: this instance's inputs and outputs. The verifier reads this
	// one.
	inout: PathBuf,
	// Full M4 witness (main's inout/non-public values plus every chip table). The prover reads
	// this.
	witness: PathBuf,
	// Proof transcript, written by the prover and read by the verifier.
	proof: PathBuf,
}

// A scratch directory per test, keyed by process id so concurrent runs cannot collide.
fn scratch_dir(name: &str) -> PathBuf {
	let dir =
		std::env::temp_dir().join(format!("binius-cli-artifacts-{}-{name}", std::process::id()));
	fs::create_dir_all(&dir).unwrap();
	dir
}

fn write_serialized<T: SerializeBytes>(value: &T, path: &Path) {
	let mut buf = Vec::new();
	value.serialize(&mut buf).unwrap();
	fs::write(path, &buf).unwrap();
}

// Compiles a one-gate circuit and fills its M4 witness.
//
// The circuit proves knowledge of a value that masks to a public output:
//
//     secret AND 0xFF00 == output
//     0x1234 AND 0xFF00 == 0x1200
//
// One hidden wire and one public wire is the smallest shape with both segments non-empty.
// That is the least the artifact files have to carry.
fn build_circuit() -> (ConstraintSystemM4, WitnessM4) {
	let builder = CircuitBuilder::new();
	let mask = builder.add_constant_64(0xFF00);
	let secret = builder.add_witness();
	let output = builder.add_inout();
	let masked = builder.band(secret, mask);
	builder.assert_eq("masked_result", masked, output);
	let circuit = builder.build_m4();

	// Only the two endpoints are assigned; the gate output is derived from them.
	let witness = circuit
		.generate_witness(|filler| {
			filler[secret] = Word(0x1234);
			filler[output] = Word(0x1200);
		})
		.unwrap();
	let cs = circuit.to_constraint_system();
	witness.verify(&cs).unwrap();

	(cs, witness)
}

// Compiles a composite M4 circuit with a 1-gate AND chip called twice, proving chip tables
// serialize and deserialize cleanly across processes.
fn build_composite_circuit_with_chip() -> (ConstraintSystemM4, WitnessM4) {
	let chip_builder = CircuitBuilder::new();
	let (x, y, z) = (chip_builder.add_inout(), chip_builder.add_inout(), chip_builder.add_inout());
	chip_builder.assert_eq("chip_and", chip_builder.band(x, y), z);
	let chip = CircuitM4::from(chip_builder.build());

	let builder = CircuitBuilder::new();
	let chip_ref = builder.add_chip(chip);
	let a0 = builder.add_witness();
	let b0 = builder.add_witness();
	let c0 = builder.add_inout();
	let a1 = builder.add_witness();
	let b1 = builder.add_witness();
	let c1 = builder.add_inout();
	builder.assert_eq("main_and0", builder.band(a0, b0), c0);
	builder.assert_eq("main_and1", builder.band(a1, b1), c1);
	builder.call_chip(chip_ref, &[a0, b0, c0]);
	builder.call_chip(chip_ref, &[a1, b1, c1]);
	let circuit = builder.build_m4();

	let witness = circuit
		.generate_witness(|filler| {
			filler[a0] = Word(0x1234_5678);
			filler[b0] = Word(0x0FF0_FF00);
			filler[c0] = Word(0x1234_5678 & 0x0FF0_FF00);
			filler[a1] = Word(0xDEAD_BEEF);
			filler[b1] = Word(0xCAFE_BABE);
			filler[c1] = Word(0xDEAD_BEEF & 0xCAFE_BABE);
		})
		.unwrap();
	let cs = circuit.to_constraint_system();
	assert_eq!(cs.chips.len(), 1);
	assert_eq!(cs.chips[0].1, 2);
	assert_eq!(witness.tables.len(), 1);
	witness.verify(&cs).unwrap();

	(cs, witness)
}

// Writes the files a prover and verifier need.
fn write_artifacts(dir: &Path, cs: &ConstraintSystemM4, witness: &WitnessM4) -> Artifacts {
	let artifacts = Artifacts {
		cs: dir.join("cs.bin"),
		inout: dir.join("inout.bin"),
		witness: dir.join("witness.bin"),
		proof: dir.join("proof.bin"),
	};

	write_serialized(cs, &artifacts.cs);
	write_serialized(&ValuesRef::new(witness.main.inout()), &artifacts.inout);
	write_serialized(witness, &artifacts.witness);

	artifacts
}

// Runs the prover binary over the constraint system and M4 witness, producing the proof.
fn run_prover(artifacts: &Artifacts) -> std::process::Output {
	Command::new(env!("CARGO_BIN_EXE_prover"))
		.arg("--cs-path")
		.arg(&artifacts.cs)
		.arg("--witness-path")
		.arg(&artifacts.witness)
		.arg("--proof-path")
		.arg(&artifacts.proof)
		.output()
		.unwrap()
}

// Runs the verifier binary, which sees only main's public inout values.
fn run_verifier(artifacts: &Artifacts) -> std::process::Output {
	Command::new(env!("CARGO_BIN_EXE_verifier"))
		.arg("--cs-path")
		.arg(&artifacts.cs)
		.arg("--pub-witness-path")
		.arg(&artifacts.inout)
		.arg("--proof-path")
		.arg(&artifacts.proof)
		.output()
		.unwrap()
}

#[test]
fn saved_artifacts_prove_and_verify_across_processes() {
	// Invariant: the files are a complete handoff, with nothing passed in memory.
	//
	// Fixture state: artifacts for the masked-AND circuit, freshly written to a scratch dir.
	let dir = scratch_dir("round-trip");
	let (cs, witness) = build_circuit();
	let artifacts = write_artifacts(&dir, &cs, &witness);

	// One process reads the constraint system and witness and writes a proof.
	let out = run_prover(&artifacts);
	assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));
	assert!(artifacts.proof.is_file(), "prover wrote no proof");

	// Another reads the shape, the inout values and that proof, and accepts.
	let out = run_verifier(&artifacts);
	assert!(out.status.success(), "verifier failed: {}", String::from_utf8_lossy(&out.stderr));

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn composite_circuit_with_chip_proves_and_verifies_across_processes() {
	// Invariant: a composite M4 circuit with chip tables round-trips through disk and verifies.
	let dir = scratch_dir("composite-chip");
	let (cs, witness) = build_composite_circuit_with_chip();
	let artifacts = write_artifacts(&dir, &cs, &witness);

	let out = run_prover(&artifacts);
	assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));
	assert!(artifacts.proof.is_file(), "prover wrote no proof");

	let out = run_verifier(&artifacts);
	assert!(out.status.success(), "verifier failed: {}", String::from_utf8_lossy(&out.stderr));

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn binius_examples_save_and_load_prove_round_trip() {
	let dir = scratch_dir("save-load-prove");
	let cs_path = dir.join("cs.bin");
	let witness_path = dir.join("witness.bin");
	let inout_path = dir.join("inout.bin");
	let kc_path = dir.join("key_collections.bin");

	// Save all artifacts for a small SHA-256 circuit.
	let out = Command::new(env!("CARGO_BIN_EXE_binius-examples"))
		.args(["sha256", "save", "--message-len", "64"])
		.arg("--cs-path")
		.arg(&cs_path)
		.arg("--witness-path")
		.arg(&witness_path)
		.arg("--pub-witness-path")
		.arg(&inout_path)
		.arg("--key-collection-path")
		.arg(&kc_path)
		.output()
		.unwrap();
	assert!(out.status.success(), "save failed: {}", String::from_utf8_lossy(&out.stderr));

	// load-prove without prebuilt key collections.
	let out = Command::new(env!("CARGO_BIN_EXE_binius-examples"))
		.args(["sha256", "load-prove"])
		.arg("--cs-path")
		.arg(&cs_path)
		.arg("--witness-path")
		.arg(&witness_path)
		.output()
		.unwrap();
	assert!(
		out.status.success(),
		"load-prove without key collections failed: {}",
		String::from_utf8_lossy(&out.stderr)
	);

	// load-prove with prebuilt key collections.
	let out = Command::new(env!("CARGO_BIN_EXE_binius-examples"))
		.args(["sha256", "load-prove"])
		.arg("--cs-path")
		.arg(&cs_path)
		.arg("--witness-path")
		.arg(&witness_path)
		.arg("--key-collection-path")
		.arg(&kc_path)
		.output()
		.unwrap();
	assert!(
		out.status.success(),
		"load-prove with key collections failed: {}",
		String::from_utf8_lossy(&out.stderr)
	);

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn verifier_rejects_a_public_segment_from_another_format_version() {
	// Invariant: a values file written to an unknown layout stops the verifier.
	//
	// Fixture state: valid artifacts and a valid proof.
	// So the version tag is the only thing left between the verifier and acceptance.
	let dir = scratch_dir("bad-version");
	let (cs, witness) = build_circuit();
	let artifacts = write_artifacts(&dir, &cs, &witness);

	let out = run_prover(&artifacts);
	assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));

	// Mutation: raise the leading version tag by one, leaving every word intact.
	//
	//     inout.bin:  [ 2 | n | word_0 .. ]
	//     expected:     1
	//     -> reject before a single word is read
	let mut bytes = fs::read(&artifacts.inout).unwrap();
	bytes[0] = bytes[0].wrapping_add(1);
	fs::write(&artifacts.inout, &bytes).unwrap();

	let out = run_verifier(&artifacts);
	assert!(!out.status.success(), "verifier accepted an unknown layout");

	// The failure names the version tag, not a downstream symptom of the wrong words.
	let stderr = String::from_utf8_lossy(&out.stderr);
	assert!(stderr.contains("ValuesData::version"), "expected a version error, got: {stderr}");

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn verifier_rejects_a_whole_public_segment_in_place_of_the_inout_values() {
	// Invariant: the file carries the inout values alone, and a longer run is not taken as one.
	// Why: that is what keeps the constants a property of the circuit, not of the instance.
	//
	// Fixture state: valid artifacts and a valid proof.
	//
	// Mutation: replace the inout file with the whole public segment, constants and all.
	//
	//     inout.bin was:  [ output ]
	//     inout.bin now:  [ all_one | 0xFF00 | output ]
	//     -> 3 words where the shape declares 1 -> reject
	let dir = scratch_dir("whole-segment");
	let (cs, witness) = build_circuit();
	let artifacts = write_artifacts(&dir, &cs, &witness);

	let out = run_prover(&artifacts);
	assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));

	write_serialized(&ValuesRef::new(witness.main.public()), &artifacts.inout);

	let out = run_verifier(&artifacts);
	assert!(!out.status.success(), "verifier accepted a whole public segment");

	// The failure names the length, so the mistake is legible without reading the bytes.
	let stderr = String::from_utf8_lossy(&out.stderr);
	assert!(
		stderr.contains("incorrect public inputs length"),
		"expected a length error, got: {stderr}"
	);

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn verifier_rejects_full_witness_in_place_of_public_inout() {
	// Invariant: `WitnessM4` begins with the same version tag and inout word prefix as
	// `ValuesData`, so the verifier must reject trailing bytes rather than silently accepting a
	// full secret witness file through `--pub-witness-path`.
	let dir = scratch_dir("full-witness-as-inout");
	let (cs, witness) = build_circuit();
	let artifacts = write_artifacts(&dir, &cs, &witness);

	let out = run_prover(&artifacts);
	assert!(out.status.success(), "prover failed: {}", String::from_utf8_lossy(&out.stderr));

	let out = Command::new(env!("CARGO_BIN_EXE_verifier"))
		.arg("--cs-path")
		.arg(&artifacts.cs)
		.arg("--pub-witness-path")
		.arg(&artifacts.witness)
		.arg("--proof-path")
		.arg(&artifacts.proof)
		.output()
		.unwrap();
	assert!(!out.status.success(), "verifier accepted a full WitnessM4 file as --pub-witness-path");

	let stderr = String::from_utf8_lossy(&out.stderr);
	assert!(stderr.contains("trailing data"), "expected a trailing-data error, got: {stderr}");

	fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn save_rejects_conflicting_output_paths() {
	// Invariant: passing the same destination for two artifacts — directly or through equivalent
	// paths like `out/shared.bin` and `out/../out/shared.bin` — fails before writing anything, so
	// a secret witness cannot overwrite a public artifact.
	let dir = scratch_dir("conflicting-save-paths");
	let out_dir = dir.join("out");
	let direct_path = out_dir.join("shared.bin");
	let alias_path = out_dir.join("..").join("out").join("shared.bin");

	for (pub_path, witness_path) in [(&direct_path, &direct_path), (&direct_path, &alias_path)] {
		let out = Command::new(env!("CARGO_BIN_EXE_binius-examples"))
			.args(["sha256", "save", "--message-len", "64"])
			.arg("--pub-witness-path")
			.arg(pub_path)
			.arg("--witness-path")
			.arg(witness_path)
			.output()
			.unwrap();
		assert!(!out.status.success(), "save accepted conflicting output paths");
		assert!(!direct_path.exists(), "conflicting save must fail before writing any file");

		let stderr = String::from_utf8_lossy(&out.stderr);
		assert!(
			stderr.contains("Conflicting output paths"),
			"expected a conflicting-path error, got: {stderr}"
		);
	}

	#[cfg(unix)]
	{
		let target_path = dir.join("witness.bin");
		let symlink_path = dir.join("public.bin");
		std::os::unix::fs::symlink(&target_path, &symlink_path).unwrap();

		let out = Command::new(env!("CARGO_BIN_EXE_binius-examples"))
			.args(["sha256", "save", "--message-len", "64"])
			.arg("--pub-witness-path")
			.arg(&symlink_path)
			.arg("--witness-path")
			.arg(&target_path)
			.output()
			.unwrap();
		assert!(!out.status.success(), "save accepted a dangling symlink output path");
		assert!(!target_path.exists(), "dangling symlink save must fail before writing any file");

		let stderr = String::from_utf8_lossy(&out.stderr);
		assert!(
			stderr.contains("dangling symlink"),
			"expected a dangling-symlink error, got: {stderr}"
		);
	}

	fs::remove_dir_all(&dir).unwrap();
}

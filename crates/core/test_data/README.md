# Test Data for Serialization Compatibility

This directory contains binary reference files used for testing serialization format compatibility.

## Files

- `constraint_system_v10.bin`: Reference binary serialization of a `ConstraintSystem` using serialization version 10.
- `constraint_system_m4_v1.bin`: Reference binary serialization of a `ConstraintSystemM4` using serialization version 1.
- `witness_m4_v1.bin`: Reference binary serialization of a `WitnessM4` using serialization version 1.
- `values_data_v1.bin`: Reference binary serialization of a `ValuesData` using serialization version 1.
- `proof_v1.bin`: Reference binary serialization of a `Proof` using serialization version 1.

## Purpose

These binary files serve as regression tests to ensure that:

1. **Backward compatibility**: Future changes to the serialization format don't accidentally break the ability to deserialize existing data.

2. **Version enforcement**: If breaking changes are made to the serialization format, developers are forced to increment the `SERIALIZATION_VERSION` constant, which will cause the compatibility tests to fail until the version is updated.

3. **Format validation**: The tests verify both the structure and content of deserialized data to ensure the format remains consistent.

## Updating Reference Files

If you make intentional breaking changes to the serialization format:

### For ConstraintSystem
1. Increment `ConstraintSystem::SERIALIZATION_VERSION`
2. Run the ignored test to regenerate the reference file:
   ```bash
   cargo test -p binius-core -- --ignored create_reference_binary
   ```
3. Rename the new file to include the new version number
4. Update test paths to reference the new file
5. Also regenerate `constraint_system_m4_v*.bin` (below), since `ConstraintSystemM4` embeds `ConstraintSystem`

### For ConstraintSystemM4
Regenerate when either `ConstraintSystemM4::SERIALIZATION_VERSION` or `ConstraintSystem::SERIALIZATION_VERSION` changes:
1. Increment `ConstraintSystemM4::SERIALIZATION_VERSION` (if the M4 wrapper format changed)
2. Run the ignored test to regenerate the reference file:
   ```bash
   cargo test -p binius-core -- --ignored create_constraint_system_m4_reference_binary
   ```
3. Rename the new file if the M4 version changed, and update test paths to reference it

### For WitnessM4
1. Increment `WitnessM4::SERIALIZATION_VERSION`
2. Run the ignored test to regenerate the reference file:
   ```bash
   cargo test -p binius-core -- --ignored create_witness_m4_reference_binary
   ```
3. Rename the new file to include the new version number
4. Update test paths to reference the new file

### For ValuesData
1. Increment `ValuesData::SERIALIZATION_VERSION`
2. Run the ignored test to regenerate the reference file:
   ```bash
   cargo test -p binius-core -- --ignored create_values_data_reference_binary
   ```
3. Rename the new file to include the new version number
4. Update test paths to reference the new file

### For Proof
1. Increment `Proof::SERIALIZATION_VERSION`
2. Run the ignored test to regenerate the reference file:
   ```bash
   cargo test -p binius-core -- --ignored create_proof_reference_binary
   ```
3. Rename the new file to include the new version number
4. Update test paths to reference the new file

## Binary Format

The binary format uses little-endian encoding and follows this structure:

### ConstraintSystem Format
1. **Version header** (4 bytes): `u32` serialization version
2. **Constants**: Vector of `Word` values
3. **Value vector shape**: the five section counts `n_const_pad`, `n_inout`, `n_inout_pad`, `n_private`, `n_private_pad`

Each `ShiftedValueIndex` within a constraint carries a value index followed by **two** shifts, inner
first — the sequence the reduction applies in order.
4. **ZERO constraints**: Vector of `ZeroConstraint` structures
5. **AND constraints**: Vector of `AndConstraint` structures
6. **IMUL constraints**: Vector of `ImulConstraint` structures
7. **BMUL constraints**: Vector of `BmulConstraint` structures

### ConstraintSystemM4 Format
1. **Version header** (4 bytes): `u32` serialization version
2. **Main embedded constraint system**: a `ConstraintSystem` followed by its `Vec<ChipCall>` (each carrying `chip_id`, `first_instance`, and `Vec<Operand>`)
3. **Chips**: `Vec<(EmbeddedConstraintSystem, usize)>`, each chip paired with its active-instance count

### WitnessM4 Format
1. **Version header** (4 bytes): `u32` serialization version
2. **Main inout words**: `Vec<Word>` holding `main.inout()`
3. **Main non-public words**: `Vec<Word>` holding `main.non_public()`
4. **Chip table count** (4 bytes): `usize` number of chip tables
5. **Chip tables**: For each chip table, `Vec<Word>` holding `table.as_words()` (wire-major hidden words across all `2^log_instances` rows)

### ValuesData Format
1. **Version header** (4 bytes): `u32` serialization version
2. **Data**: Vector of `Word` values holding a standalone value-vector word segment (such as public inout values for a verifier)

### Proof Format
1. **Version header** (4 bytes): `u32` serialization version
2. **Challenger type**: String identifying the challenger (e.g., "HasherChallenger<Sha256>")
3. **Transcript data**: Vector of bytes containing the proof transcript

All data uses the platform-independent `SerializeBytes`/`DeserializeBytes` traits from `binius-utils`.

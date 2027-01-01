// Copyright 2026-2027 The Binius Developers

//! The witness for an M4 constraint system: the main chip's values and one table per chip.

use std::borrow::Cow;

use binius_utils::{
	checked_arithmetics::log2_ceil_usize,
	serialization::{DeserializeBytes, SerializationError, SerializeBytes},
};
use bytes::{Buf, BufMut};

use super::{ChipInstances, ConstraintSystemM4};
use crate::{ValueTable, ValueVec, ValueVecLayout, Word, error::VerificationM4Error};

/// A full M4 witness: the main chip's values and one [`ValueTable`] per chip of a
/// [`ConstraintSystemM4`].
///
/// The tables are indexed by chip ID, so `tables[i]` holds every instance of chip `i`. One row of a
/// table is one invocation of that chip: the chip's local constraints must hold on the row, and the
/// row's inout values must be matched by exactly one chip call elsewhere in the system.
///
/// Generating one is the circuit frontend's business, since it takes circuits to evaluate — see
/// `CircuitM4::generate_witness`. This crate is where one is checked and serialized.
#[derive(Debug)]
pub struct WitnessM4 {
	/// The values of the main chip, which runs once.
	pub main: ValueVec,
	/// The instances of each chip, indexed by chip ID.
	pub tables: Vec<ValueTable>,
}

impl WitnessM4 {
	/// Serialization format version for compatibility checking.
	pub const SERIALIZATION_VERSION: u32 = 1;

	/// Checks that this witness satisfies an M4 constraint system.
	///
	/// [`ConstraintSystemM4::verify`] checks the local constraints of every instance and matches
	/// every chip call against the instance serving it. It reads the instances one at a time, so a
	/// table is never expanded into value vectors whole: the tables are the witness, and they stay
	/// the only copy of it.
	pub fn verify(&self, cs: &ConstraintSystemM4) -> Result<(), VerificationM4Error> {
		cs.verify(
			&self.main,
			&TableInstances {
				tables: &self.tables,
				cs,
			},
		)
	}

	/// Deserializes an M4 witness against the [`ConstraintSystemM4`] that describes its shape.
	///
	/// `WitnessM4` deliberately does not implement [`DeserializeBytes`]: main's constants and each
	/// chip's layout and active-instance count live in `ConstraintSystemM4`, not in the witness
	/// file, so decoding requires the system alongside the bytes.
	///
	/// Each decoded chip [`ValueTable`] reconstructs its [`ValueVecLayout`] with
	/// `n_witness = chip.cs.n_private`, `n_internal = 0`, and `n_scratch = 0` — the constraint
	/// system does not distinguish declared witness words from gate-created internal ones, and
	/// scratch words are not committed.
	///
	/// This method validates the serialization version and segment/table shapes. Call
	/// [`Self::verify`] to check that the decoded words satisfy the constraints and chip calls.
	pub fn deserialize(
		mut read_buf: impl Buf,
		cs: &ConstraintSystemM4,
	) -> Result<Self, SerializationError> {
		let version = u32::deserialize(&mut read_buf)?;
		if version != Self::SERIALIZATION_VERSION {
			return Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::version",
			});
		}

		let inout = Vec::<Word>::deserialize(&mut read_buf)?;
		if inout.len() != cs.main.cs.n_inout {
			return Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::main_inout",
			});
		}

		let non_public = Vec::<Word>::deserialize(&mut read_buf)?;
		if non_public.len() != cs.main.cs.n_private {
			return Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::main_non_public",
			});
		}

		let n_tables = usize::deserialize(&mut read_buf)?;
		if n_tables != cs.chips.len() {
			return Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::tables",
			});
		}

		let tables = cs
			.chips
			.iter()
			.map(|(chip, n_active)| {
				let words = Vec::<Word>::deserialize(&mut read_buf)?;
				let log_instances = log2_ceil_usize(*n_active);
				let layout = ValueVecLayout {
					n_const: chip.cs.n_const(),
					n_inout: chip.cs.n_inout,
					n_witness: chip.cs.n_private,
					n_internal: 0,
					n_scratch: 0,
				};
				let n_hidden_words = layout.combined_len() - layout.offset_inout();
				let expected_len = u32::try_from(log_instances)
					.ok()
					.and_then(|shift| 1usize.checked_shl(shift))
					.and_then(|n| n_hidden_words.checked_mul(n));
				if expected_len != Some(words.len()) {
					return Err(SerializationError::InvalidConstruction {
						name: "WitnessM4::table",
					});
				}
				Ok(ValueTable::from_hidden_words(layout, log_instances, words))
			})
			.collect::<Result<Vec<_>, _>>()?;

		let main = cs.main.cs.value_vec_from_data(&inout, &non_public);
		Ok(Self { main, tables })
	}
}

impl SerializeBytes for WitnessM4 {
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		Self::SERIALIZATION_VERSION.serialize(&mut write_buf)?;
		self.main.inout().serialize(&mut write_buf)?;
		self.main.non_public().serialize(&mut write_buf)?;
		self.tables.len().serialize(&mut write_buf)?;
		self.tables
			.iter()
			.try_for_each(|table| table.as_words().serialize(&mut write_buf))
	}
}

/// A witness's tables read as chip instances, each built when it is asked for.
///
/// The constants are the one part of an instance a table does not store, so the system is held
/// alongside to supply them.
struct TableInstances<'a> {
	tables: &'a [ValueTable],
	cs: &'a ConstraintSystemM4,
}

impl ChipInstances for TableInstances<'_> {
	fn n_chips(&self) -> usize {
		self.tables.len()
	}

	fn n_instances(&self, chip_id: usize) -> usize {
		self.tables[chip_id].n_instances()
	}

	fn instance(&self, chip_id: usize, row: usize) -> Cow<'_, ValueVec> {
		let constants = &self.cs.chips[chip_id].0.cs.constants;
		Cow::Owned(self.tables[chip_id].instance_value_vec(row, constants))
	}
}

#[cfg(test)]
mod tests {
	use std::{fs, iter, path::Path};

	use super::*;
	use crate::{
		AndConstraint, ShiftedValueIndex, ValueIndex, ZeroConstraint,
		m4::{ChipCall, EmbeddedConstraintSystem},
	};

	/// Builds a chip-less M4 constraint system and a satisfying witness.
	fn create_chipless_system_and_witness() -> (ConstraintSystemM4, WitnessM4) {
		let layout = ValueVecLayout {
			n_const: 1,
			n_inout: 2,
			n_witness: 1,
			n_internal: 0,
			n_scratch: 0,
		};
		let mut main_cs = layout.constraint_system_shape(vec![Word::from_u64(0x1111_2222)]);
		main_cs.and_constraints.push(AndConstraint::plain_abc(
			[ValueIndex::inout(0)],
			[ValueIndex::inout(1)],
			[ValueIndex::private(0)],
		));

		let cs = ConstraintSystemM4 {
			main: EmbeddedConstraintSystem {
				cs: main_cs,
				chip_calls: Vec::new(),
			},
			chips: Vec::new(),
		};
		cs.validate().unwrap();

		let a = Word::from_u64(0xf0f0_0f0f);
		let b = Word::from_u64(0x0ff0_ff00);
		let main = cs.main.cs.value_vec_from_data(&[a, b], &[a & b]);
		let witness = WitnessM4 {
			main,
			tables: Vec::new(),
		};
		witness.verify(&cs).unwrap();
		(cs, witness)
	}

	/// Builds a validated two-chip M4 constraint system and a satisfying witness with non-trivial
	/// constants, nested chip calls, and power-of-two table padding (3 active instances -> 4 rows
	/// on chip 0, 3 active instances -> 4 rows on chip 1).
	fn create_multi_chip_system_and_witness() -> (ConstraintSystemM4, WitnessM4) {
		let main_layout = ValueVecLayout {
			n_const: 1,
			n_inout: 3,
			n_witness: 2,
			n_internal: 0,
			n_scratch: 0,
		};
		let mut main_cs = main_layout.constraint_system_shape(vec![Word::from_u64(0xdead_beef)]);
		main_cs.zero_constraints.push(ZeroConstraint::plain([
			ValueIndex::inout(0),
			ValueIndex::constant(0),
			ValueIndex::private(0),
		]));

		// Main calls chip 0 three times (so chip 0 has 3 active instances, padded to 4 rows).
		let main_calls = vec![
			ChipCall {
				chip_id: 0,
				first_instance: 0,
				inout: vec![
					vec![ShiftedValueIndex::plain(ValueIndex::inout(0))],
					vec![ShiftedValueIndex::plain(ValueIndex::inout(1))],
				],
			},
			ChipCall {
				chip_id: 0,
				first_instance: 1,
				inout: vec![
					vec![ShiftedValueIndex::plain(ValueIndex::inout(1))],
					vec![ShiftedValueIndex::plain(ValueIndex::inout(2))],
				],
			},
			ChipCall {
				chip_id: 0,
				first_instance: 2,
				inout: vec![
					vec![ShiftedValueIndex::plain(ValueIndex::private(0))],
					vec![ShiftedValueIndex::plain(ValueIndex::private(1))],
				],
			},
		];

		// Chip 0 checks `inout(0) & inout(1) == private(0)` and forwards `private(0)` to chip 1.
		let chip0_layout = ValueVecLayout {
			n_const: 1,
			n_inout: 2,
			n_witness: 1,
			n_internal: 0,
			n_scratch: 0,
		};
		let mut chip0_cs = chip0_layout.constraint_system_shape(vec![Word::from_u64(0xcafe_babe)]);
		chip0_cs.and_constraints.push(AndConstraint::plain_abc(
			[ValueIndex::inout(0)],
			[ValueIndex::inout(1)],
			[ValueIndex::private(0)],
		));
		let chip0 = EmbeddedConstraintSystem {
			cs: chip0_cs,
			chip_calls: vec![ChipCall {
				chip_id: 1,
				first_instance: 0,
				inout: vec![vec![ShiftedValueIndex::plain(ValueIndex::private(0))]],
			}],
		};

		// Chip 1 checks `inout(0) ^ private(0) == 0`.
		let chip1_layout = ValueVecLayout {
			n_const: 0,
			n_inout: 1,
			n_witness: 1,
			n_internal: 0,
			n_scratch: 0,
		};
		let mut chip1_cs = chip1_layout.constraint_system_shape(Vec::new());
		chip1_cs
			.zero_constraints
			.push(ZeroConstraint::plain([ValueIndex::inout(0), ValueIndex::private(0)]));
		let chip1 = EmbeddedConstraintSystem {
			cs: chip1_cs,
			chip_calls: Vec::new(),
		};

		let cs = ConstraintSystemM4 {
			main: EmbeddedConstraintSystem {
				cs: main_cs,
				chip_calls: main_calls,
			},
			chips: vec![(chip0, 3), (chip1, 3)],
		};
		cs.validate().unwrap();

		let c0 = Word::from_u64(0xdead_beef);
		let in0 = Word::from_u64(0x1234_5678_9abc_def0);
		let in1 = Word::from_u64(0xfedc_ba98_7654_3210);
		let in2 = Word::from_u64(0x0f0f_f0f0_aaaa_5555);
		let priv0 = in0 ^ c0;
		let priv1 = Word::from_u64(0x5555_aaaa_3333_cccc);
		let main = cs
			.main
			.cs
			.value_vec_from_data(&[in0, in1, in2], &[priv0, priv1]);

		// Four rows (3 active + 1 padding repeat of the 3rd row), wire-major:
		// row 0 = inout(0), row 1 = inout(1), row 2 = private(0).
		let c0_in0 = [in0, in1, priv0, priv0];
		let c0_in1 = [in1, in2, priv1, priv1];
		let c0_priv0 = [in0 & in1, in1 & in2, priv0 & priv1, priv0 & priv1];
		let chip0_words = c0_in0
			.into_iter()
			.chain(c0_in1)
			.chain(c0_priv0)
			.collect::<Vec<_>>();
		let table0 = ValueTable::from_hidden_words(chip0_layout, 2, chip0_words);

		// Chip 1 has 2 hidden words (inout(0), private(0)) across 4 instances.
		let chip1_words = c0_priv0.into_iter().chain(c0_priv0).collect::<Vec<_>>();
		let table1 = ValueTable::from_hidden_words(chip1_layout, 2, chip1_words);

		let witness = WitnessM4 {
			main,
			tables: vec![table0, table1],
		};
		witness.verify(&cs).unwrap();
		(cs, witness)
	}

	fn assert_witnesses_equal(actual: &WitnessM4, expected: &WitnessM4) {
		assert_eq!(actual.main.combined_witness(), expected.main.combined_witness());
		assert_eq!(actual.tables.len(), expected.tables.len());
		for (actual_table, expected_table) in iter::zip(&actual.tables, &expected.tables) {
			assert_eq!(actual_table.log_instances(), expected_table.log_instances());
			assert_eq!(actual_table.as_words(), expected_table.as_words());
		}
	}

	#[test]
	fn round_trip_chipless_witness() {
		let (cs, witness) = create_chipless_system_and_witness();

		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		let deserialized = WitnessM4::deserialize(buf.as_slice(), &cs).unwrap();
		assert_witnesses_equal(&deserialized, &witness);
		deserialized.verify(&cs).unwrap();
	}

	#[test]
	fn round_trip_multi_chip_witness() {
		let (cs, witness) = create_multi_chip_system_and_witness();

		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		let deserialized = WitnessM4::deserialize(buf.as_slice(), &cs).unwrap();
		assert_witnesses_equal(&deserialized, &witness);
		deserialized.verify(&cs).unwrap();
	}

	#[test]
	fn deserialize_rejects_version_mismatch() {
		let (cs, witness) = create_chipless_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();
		buf[..4].copy_from_slice(&(WitnessM4::SERIALIZATION_VERSION + 1).to_le_bytes());

		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::version",
			})
		));
	}

	#[test]
	fn deserialize_rejects_wrong_main_inout_len() {
		let (mut cs, witness) = create_chipless_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		cs.main.cs.n_inout += 1;
		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::main_inout",
			})
		));
	}

	#[test]
	fn deserialize_rejects_wrong_main_non_public_len() {
		let (mut cs, witness) = create_chipless_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		cs.main.cs.n_private += 1;
		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::main_non_public",
			})
		));
	}

	#[test]
	fn deserialize_rejects_wrong_table_count() {
		let (mut cs, witness) = create_multi_chip_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		cs.chips.pop();
		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::tables",
			})
		));
	}

	#[test]
	fn deserialize_rejects_wrong_table_word_len() {
		let (mut cs, witness) = create_multi_chip_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		// Bumping active instances from 3 to 5 raises log_instances from 2 to 3.
		cs.chips[0].1 = 5;
		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::InvalidConstruction {
				name: "WitnessM4::table",
			})
		));
	}

	#[test]
	fn deserialize_rejects_truncated_bytes() {
		let (cs, witness) = create_multi_chip_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();
		buf.truncate(buf.len() - 1);

		assert!(matches!(
			WitnessM4::deserialize(buf.as_slice(), &cs),
			Err(SerializationError::NotEnoughBytes)
		));
	}

	/// Regenerates the reference binary file for `WitnessM4` version compatibility testing.
	/// Run: `cargo test -p binius-core -- --ignored create_witness_m4_reference_binary`.
	#[test]
	#[ignore]
	fn create_witness_m4_reference_binary() {
		let (_, witness) = create_multi_chip_system_and_witness();
		let mut buf = Vec::new();
		witness.serialize(&mut buf).unwrap();

		let path = Path::new("test_data/witness_m4_v1.bin");
		if let Some(parent) = path.parent() {
			fs::create_dir_all(parent).unwrap();
		}
		fs::write(path, &buf).unwrap();
	}

	#[test]
	fn reference_binary_deserializes_at_current_version() {
		let bytes = include_bytes!("../../../test_data/witness_m4_v1.bin");

		assert_eq!(
			&bytes[..4],
			&WitnessM4::SERIALIZATION_VERSION.to_le_bytes(),
			"Binary file version mismatch. If you made breaking changes, increment WitnessM4::SERIALIZATION_VERSION"
		);

		let (cs, expected) = create_multi_chip_system_and_witness();
		let deserialized = WitnessM4::deserialize(bytes.as_slice(), &cs).unwrap();
		assert_witnesses_equal(&deserialized, &expected);
		deserialized.verify(&cs).unwrap();
	}
}

// Copyright 2026-2027 The Binius Developers

//! The partial evaluations of the bit columns of a word list, as a sumcheck binds them.

use std::array;

use binius_alloc::{Allocator, VecLike};
use binius_compute::{Column, Compute};
use binius_compute_fast::FastCompute;
use binius_core::word::Word;
use binius_field::{
	BinaryField, Divisible, PackedField, U2, U4, Underlier,
	linear_transformation::{
		BytewiseLookupTransformationFactory, LinearTransformationFactory,
		OutputWrappingTransformationFactory, Transformation,
	},
};
use binius_math::{
	FieldBuffer, FieldSlice, FieldSliceMut, FieldVec, bit_reverse::reverse_bits,
	multilinear::eq::eq_ind_partial_eval_scalars,
};
use binius_utils::rayon::{
	prelude::*,
	task_size::{IndexedParallelIteratorExt, WorkPerItem},
};

use super::transpose_bits::transpose_bits;

/// The one-bit multilinears of a word list, folded high to low.
///
/// [`Self::new`] holds all 64 bit columns, selector `b` being the multilinear whose `i`-th value is
/// bit `b` of word `i`. [`Self::new_bit`] holds a single one, selector 0. The sumcheck binds its
/// highest variable first.
///
/// For the first `h = min(n_vars, Word::LOG_BITS)` rounds the selectors stay transparent: their
/// values are read off the bit-transposed words by byte-table lookups against the tensor of the
/// challenges so far. Round `h` folds every block word into one buffer, which then folds as usual.
/// With `S` selectors, its element `lo * S + b` is selector `b` at index `lo`, so binding the
/// highest variable binds it for every selector at once.
///
/// # Lookups
///
/// With `C = 2^(n_vars - h)`, after `r < h` rounds the remaining index is `hi_rest * C + lo`, with
/// `hi_rest` the low `h - r` bits of `hi`. The `2^r` bound rows of `hi_rest` sit at bits
/// `[g * 2^r, (g + 1) * 2^r)` of word `lo * S + b`, with `g = bitrev_{h-r}(hi_rest)`, and the
/// bit at offset `p` there carries the tensor weight `p`.
pub struct BinarySwitchover<'alloc, P: PackedField, A: Allocator> {
	compute: &'alloc FastCompute<P, A>,
	n_vars: usize,
	/// The log of the selector count `S`.
	log_selectors: usize,
	/// The challenges bound so far.
	challenges: Vec<P::Scalar>,
	/// Always `Some` between calls; briefly emptied during `fold` so the owned buffer can move
	/// into `Compute::fold_highest_var` without copying.
	state: Option<SwitchoverState<A::Vec<Word>, FieldVec<P, A>>>,
}

/// The selectors before and after the switchover, owned or borrowed.
enum SwitchoverState<Blocks, Folded> {
	/// One block of `S` words per column, bit-transposed as [`transpose_bits`] lays them out.
	Pre { blocks: Blocks },
	/// The partial evaluations of all `S` selectors, element `lo * S + b`.
	Post(Folded),
}

/// A borrowed view of the selectors' current partial evaluations.
///
/// Unlike the [`BinarySwitchover`] it borrows from, it is shared across threads whatever the
/// allocator's buffers are.
pub struct Selectors<'a, P: PackedField> {
	n_vars: usize,
	log_selectors: usize,
	challenges: &'a [P::Scalar],
	state: SwitchoverState<&'a [Word], FieldSlice<'a, P>>,
}

impl<'alloc, F, P, A> BinarySwitchover<'alloc, P, A>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	A: Allocator,
{
	/// Builds the selectors of `words`, read as `n_vars`-variate with missing words zero.
	///
	/// ## Preconditions
	///
	/// * `words.len() <= 1 << n_vars`
	pub fn new(compute: &'alloc FastCompute<P, A>, words: &[Word], n_vars: usize) -> Self {
		let alloc = compute.alloc_ref();
		let state = if n_vars == 0 {
			// No variable to bind, so the selectors are the bits of the one word.
			let bits = array::from_fn::<_, { Word::BITS }, _>(|b| {
				F::from_bool(words.first().is_some_and(|word| word.extract_bit(b)))
			});
			SwitchoverState::Post(FieldBuffer::from_values_in(alloc, &bits))
		} else {
			SwitchoverState::Pre {
				blocks: transpose_bits(alloc, words, n_vars),
			}
		};
		Self {
			compute,
			n_vars,
			log_selectors: Word::LOG_BITS,
			challenges: Vec::new(),
			state: Some(state),
		}
	}

	/// Builds the one selector of bit `bit` of `words`, read as `n_vars`-variate with missing words
	/// zero.
	///
	/// It keeps one word per column where [`Self::new`] keeps 64.
	///
	/// ## Preconditions
	///
	/// * `words.len() <= 1 << n_vars`
	pub fn new_bit(
		compute: &'alloc FastCompute<P, A>,
		words: &[Word],
		bit: usize,
		n_vars: usize,
	) -> Self {
		assert!(words.len() <= 1 << n_vars, "words.len() must not exceed 2^n_vars");

		let alloc = compute.alloc_ref();
		let h = n_vars.min(Word::LOG_BITS);
		let n_cols = 1 << (n_vars - h);
		let column_bit = |i: usize| words.get(i).is_some_and(|word| word.extract_bit(bit));
		let state = if n_vars == 0 {
			let value = F::from_bool(column_bit(0));
			SwitchoverState::Post(FieldBuffer::from_values_in(alloc, &[value]))
		} else {
			// The column's one word per block, laid out as `transpose_bits` lays out word `bit`.
			let mut blocks = alloc.alloc::<Word>(n_cols);
			blocks.resize(n_cols, Word::ZERO);
			// A tile of columns reads each row `hi` as one sequential run of words.
			const TILE: usize = 512;
			blocks
				.par_chunks_mut(TILE)
				.enumerate()
				.for_each(|(tile_index, tile)| {
					for hi in 0..1 << h {
						let row_start = hi * n_cols + tile_index * TILE;
						let shift = reverse_bits(hi, h as u32);
						for (offset, block) in tile.iter_mut().enumerate() {
							block.0 |= (column_bit(row_start + offset) as u64) << shift;
						}
					}
				});
			SwitchoverState::Pre { blocks }
		};
		Self {
			compute,
			n_vars,
			log_selectors: 0,
			challenges: Vec::new(),
			state: Some(state),
		}
	}

	/// Borrows the selectors' current partial evaluations.
	pub fn selectors(&self) -> Selectors<'_, P> {
		let state = match self
			.state
			.as_ref()
			.expect("state is always present between calls")
		{
			SwitchoverState::Pre { blocks } => SwitchoverState::Pre {
				blocks: &blocks[..],
			},
			SwitchoverState::Post(folded) => SwitchoverState::Post(folded.as_view()),
		};
		Selectors {
			n_vars: self.n_vars,
			log_selectors: self.log_selectors,
			challenges: &self.challenges,
			state,
		}
	}

	/// Binds the highest remaining variable of every selector to `challenge`.
	///
	/// Binding the last of the first `min(n_vars, Word::LOG_BITS)` variables runs the switchover:
	/// every word folds against the tensor of the challenges.
	pub fn fold(&mut self, challenge: F) {
		self.challenges.push(challenge);
		let state = self
			.state
			.take()
			.expect("state is always present between calls");
		self.state = Some(match state {
			SwitchoverState::Post(folded) => SwitchoverState::Post(
				self.compute.exec(
					self.compute
						.fold_highest_var(Column::Owned(folded), challenge),
				),
			),
			SwitchoverState::Pre { blocks }
				if self.challenges.len() == self.n_vars.min(Word::LOG_BITS) =>
			{
				let weights = padded_tensor(&self.challenges);
				SwitchoverState::Post(
					self.compute
						.exec(self.compute.fold_words(&blocks, &weights)),
				)
			}
			pre @ SwitchoverState::Pre { .. } => pre,
		});
	}

	/// The selectors' values at the bound point.
	///
	/// ## Preconditions
	///
	/// * every variable has been folded
	pub fn finish(self) -> Vec<F> {
		assert_eq!(self.challenges.len(), self.n_vars, "every variable has been folded");
		let Some(SwitchoverState::Post(folded)) = self.state else {
			unreachable!("the switchover runs by the last fold");
		};
		(0..1 << self.log_selectors)
			.map(|selector| folded.get(selector))
			.collect()
	}
}

impl<F, P> Selectors<'_, P>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
{
	/// Writes the two halves of the `chunk_index`-th aligned chunk of `2^chunk_vars` values of
	/// selector `selector`'s current partial evaluation to `scratch`: its highest variable clear,
	/// then set.
	///
	/// ## Preconditions
	///
	/// * not [`Self::is_binary`], whose values [`Self::fill_bit_masks`] writes instead
	/// * `chunk_vars` is below the remaining variable count
	/// * both scratch buffers hold `2^chunk_vars` values
	pub fn fill_halves(
		&self,
		selector: usize,
		chunk_vars: usize,
		chunk_index: usize,
		scratch: [FieldSliceMut<'_, P>; 2],
	) {
		let half_vars = self.n_vars - self.challenges.len() - 1;
		assert!(chunk_vars <= half_vars);
		assert!(scratch.iter().all(|half| half.log_len() == chunk_vars));

		let start = chunk_index << chunk_vars;
		match &self.state {
			// Round `r` reads `2^r`-bit groups of a word, so each round has its own underlier.
			SwitchoverState::Pre { blocks } => match self.challenges.len() {
				0 => unreachable!("binary selector values are filled as masks"),
				1 => self.fill_lookups::<U2, u8>(blocks, selector, half_vars, start, scratch),
				2 => self.fill_lookups::<U4, u8>(blocks, selector, half_vars, start, scratch),
				3 => self.fill_lookups::<u8, u8>(blocks, selector, half_vars, start, scratch),
				4 => self.fill_lookups::<u16, u16>(blocks, selector, half_vars, start, scratch),
				5 => self.fill_lookups::<u32, u32>(blocks, selector, half_vars, start, scratch),
				_ => unreachable!("the switchover runs once Word::LOG_BITS variables are bound"),
			},
			SwitchoverState::Post(folded) => {
				fill(scratch, start, |index, half| {
					folded.get((half << half_vars | index) << self.log_selectors | selector)
				});
			}
		}
	}

	/// [`Self::fill_groups`] through a lookup of each group against the tensor of the challenges.
	///
	/// `UIn` is the lookup's input, a byte at least, which a sub-byte group widens to.
	fn fill_lookups<UGroup, UIn>(
		&self,
		blocks: &[Word],
		selector: usize,
		half_vars: usize,
		start: usize,
		scratch: [FieldSliceMut<'_, P>; 2],
	) where
		u64: Divisible<UGroup>,
		UIn: Underlier + Divisible<u8> + From<UGroup>,
	{
		let mut weights = eq_ind_partial_eval_scalars(self.challenges);
		weights.resize(UIn::BITS, F::ZERO);
		let lookup = OutputWrappingTransformationFactory::<_, UIn, F>::new(
			BytewiseLookupTransformationFactory,
		)
		.create(&weights);
		self.fill_groups(blocks, selector, half_vars, start, scratch, |group| {
			lookup.transform(&UIn::from(group))
		});
	}

	/// Writes the halves from the groups of `UGroup` bits of the selector's words.
	///
	/// After `r` rounds a word holds `2^(6-r)` groups of `2^r` bits. The two halves are the
	/// adjacent groups `2g'` and `2g' + 1`, where `g'` is the bit-reversed index within the half.
	fn fill_groups<UGroup, Value>(
		&self,
		blocks: &[Word],
		selector: usize,
		half_vars: usize,
		start: usize,
		scratch: [FieldSliceMut<'_, P>; 2],
		value: Value,
	) where
		u64: Divisible<UGroup>,
		Value: Fn(UGroup) -> F + Sync,
	{
		fill(scratch, start, |index, half| {
			let (word, g) = self.group_word(blocks, selector, half_vars, index);
			value(Divisible::<UGroup>::get(&word.0, 2 * g + half))
		});
	}

	/// The word of selector `selector` holding the halves' values at `index`, and the index `g'`
	/// within the half of their groups, `2g'` and `2g' + 1`.
	const fn group_word(
		&self,
		blocks: &[Word],
		selector: usize,
		half_vars: usize,
		index: usize,
	) -> (Word, usize) {
		let log_cols = self.n_vars.saturating_sub(Word::LOG_BITS);
		let g = reverse_bits(index >> log_cols, (half_vars - log_cols) as u32);
		let word = blocks[(index & ((1 << log_cols) - 1)) << self.log_selectors | selector];
		(word, g)
	}

	/// Whether no variable is bound yet, so every selector value is a bit.
	pub const fn is_binary(&self) -> bool {
		self.challenges.is_empty()
	}

	/// Writes the halves of the chunk [`Self::fill_halves`] would, as lane masks rather than field
	/// values: `masks[0]` selects the lanes where the selector is 1 with its highest variable set,
	/// and `masks[1]` the lanes where the two halves differ, i.e. where their sum is 1.
	///
	/// ## Preconditions
	///
	/// * [`Self::is_binary`]
	/// * `chunk_vars` is below the remaining variable count
	/// * both mask buffers hold one mask per packed element of a `2^chunk_vars`-value chunk
	pub fn fill_bit_masks(
		&self,
		selector: usize,
		chunk_vars: usize,
		chunk_index: usize,
		[masks_1, masks_inf]: [&mut [P::Mask]; 2],
	) {
		assert!(self.is_binary());
		let SwitchoverState::Pre { blocks } = &self.state else {
			unreachable!("the switchover runs after the first fold");
		};
		let half_vars = self.n_vars - 1;
		assert!(chunk_vars <= half_vars);

		let start = chunk_index << chunk_vars;
		// A chunk narrower than `P` repeats its values across the spare lanes, as `fill` does.
		let mask = (1 << chunk_vars) - 1;
		let bits = |index: usize| {
			let (word, g) = self.group_word(blocks, selector, half_vars, start + (index & mask));
			let pair = word.0 >> (2 * g);
			(pair & 2 != 0, pair & 1 != (pair >> 1) & 1)
		};
		for (i, (mask_1, mask_inf)) in masks_1.iter_mut().zip(masks_inf).enumerate() {
			let lanes = || (0..P::WIDTH).map(|lane| bits(i * P::WIDTH + lane));
			*mask_1 = P::make_mask(lanes().map(|(bit_1, _)| bit_1));
			*mask_inf = P::make_mask(lanes().map(|(_, bit_inf)| bit_inf));
		}
	}
}

/// Writes `value(start + i, half)` to element `i` of `scratch[half]`.
///
/// A scratch buffer narrower than `P` repeats its values across the spare lanes.
fn fill<P: PackedField>(
	[mut scratch_0, mut scratch_1]: [FieldSliceMut<'_, P>; 2],
	start: usize,
	value: impl Fn(usize, usize) -> P::Scalar + Sync,
) {
	let mask = scratch_0.len() - 1;
	(scratch_0.as_mut(), scratch_1.as_mut())
		.into_par_iter()
		.enumerate()
		.with_min_task(WorkPerItem::FieldMuls)
		.for_each(|(i, (packed_0, packed_1))| {
			let index = |lane| start + ((i * P::WIDTH + lane) & mask);
			*packed_0 = P::from_fn(|lane| value(index(lane), 0));
			*packed_1 = P::from_fn(|lane| value(index(lane), 1));
		});
}

/// The tensor of `challenges` with one weight per bit position, zero past its `2^r` weights.
fn padded_tensor<F: BinaryField>(challenges: &[F]) -> [F; Word::BITS] {
	let tensor = eq_ind_partial_eval_scalars(challenges);
	let mut weights = [F::ZERO; Word::BITS];
	weights[..tensor.len()].copy_from_slice(&tensor);
	weights
}

#[cfg(test)]
mod tests {
	use binius_field::{Field, FieldOps, Maskable};
	use binius_math::{
		multilinear::{evaluate::evaluate, fold::fold_highest_var_inplace},
		test_utils::{B128, Packed128b, random_scalars},
	};
	use proptest::prelude::*;
	use rand::prelude::*;

	use super::*;

	type P = Packed128b;

	fn n_vars_len_rounds() -> impl Strategy<Value = (usize, usize, usize)> {
		(0..=12usize).prop_flat_map(|n_vars| (Just(n_vars), 0..=1usize << n_vars, 0..=n_vars))
	}

	proptest! {
		#[test]
		fn matches_folded_bit_columns((n_vars, n_words, n_rounds) in n_vars_len_rounds(), seed: u64) {
			let mut rng = StdRng::seed_from_u64(seed);
			let words = (0..n_words).map(|_| Word::from_u64(rng.random())).collect::<Vec<_>>();
			let challenges = random_scalars::<B128>(&mut rng, n_rounds);

			let mut columns = (0..Word::BITS)
				.map(|b| {
					(0..1 << n_vars)
						.map(|i| {
							let bit = words.get(i).is_some_and(|word| word.extract_bit(b));
							B128::from_bool(bit)
						})
						.collect::<FieldBuffer<P>>()
				})
				.collect::<Vec<_>>();
			let unfolded = columns.clone();

			// A single-bit switchover must agree with the full one on its bit.
			let bit = rng.random_range(0..Word::BITS);
			let compute = FastCompute::<P>::new();
			let mut switchover = BinarySwitchover::<P, _>::new(&compute, &words, n_vars);
			let mut bit_switchover =
				BinarySwitchover::<P, _>::new_bit(&compute, &words, bit, n_vars);
			for &challenge in &challenges {
				switchover.fold(challenge);
				bit_switchover.fold(challenge);
				for column in &mut columns {
					fold_highest_var_inplace(column, challenge);
				}
			}

			let remaining = n_vars - n_rounds;
			if remaining == 0 {
				let mut point = challenges;
				point.reverse();
				let evals = switchover.finish();
				for (b, column) in unfolded.iter().enumerate() {
					prop_assert_eq!(evals[b], evaluate(column, &point), "b={}", b);
				}
				prop_assert_eq!(bit_switchover.finish(), vec![evals[bit]]);
				return Ok(());
			}

			// Every selector of the full switchover, then the single-bit one's only selector.
			let full_selectors = switchover.selectors();
			let bit_selectors = bit_switchover.selectors();
			let cases = (0..Word::BITS)
				.map(|b| (&full_selectors, b, &columns[b]))
				.chain([(&bit_selectors, 0, &columns[bit])])
				.collect::<Vec<_>>();
			for chunk_vars in 0..remaining {
				let mut scratch = [FieldBuffer::zeros(chunk_vars), FieldBuffer::zeros(chunk_vars)];
				let mut masks = [(); 2].map(|_| {
					vec![P::make_mask(std::iter::empty()); scratch[0].as_ref().len()]
				});
				for &(selectors, b, column) in &cases {
					let (half_0, half_1) = column.split_half();
					for chunk_index in 0..1 << (remaining - 1 - chunk_vars) {
						let [scratch_0, scratch_1] = &mut scratch;
						if selectors.is_binary() {
							// The masks select the ones of `half_1` and of `half_0 + half_1`.
							let [masks_1, masks_inf] = &mut masks;
							selectors.fill_bit_masks(b, chunk_vars, chunk_index, [masks_1, masks_inf]);
							for (scratch, masks) in [(&mut *scratch_0, &masks[0]), (&mut *scratch_1, &masks[1])] {
								for (value, mask) in scratch.as_mut().iter_mut().zip(masks) {
									*value = P::broadcast(B128::ONE).select(mask);
								}
							}
							let half_0 = half_0.chunk(chunk_vars, chunk_index);
							let half_1 = half_1.chunk(chunk_vars, chunk_index);
							let half_inf = half_0.iter_scalars().zip(half_1.iter_scalars()).map(|(x, y)| x + y).collect::<Vec<_>>();
							let half_inf = FieldBuffer::<P>::from_values(&half_inf);
							prop_assert_eq!(scratch[0].as_view(), half_1);
							prop_assert_eq!(scratch[1].as_view(), half_inf.as_view());
							continue;
						}
						selectors.fill_halves(
							b,
							chunk_vars,
							chunk_index,
							[scratch_0.as_mut_view(), scratch_1.as_mut_view()],
						);
						prop_assert_eq!(scratch[0].as_view(), half_0.chunk(chunk_vars, chunk_index));
						prop_assert_eq!(scratch[1].as_view(), half_1.chunk(chunk_vars, chunk_index));
					}
				}
			}
		}
	}
}

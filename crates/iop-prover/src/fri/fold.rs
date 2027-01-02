// Copyright 2024-2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use std::{iter, mem, ops::Deref};

use binius_alloc::Allocator;
use binius_compute::Compute;
use binius_compute_fast::FastCompute;
use binius_field::{BinaryField, Field, PackedField};
use binius_iop::fri::{FRIParams, fold::fold_chunk};
use binius_math::{
	FieldBuffer, FieldSlice, inner_product::inner_product_buffers, ntt::AdditiveNTT,
};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
use tracing::instrument;

use super::query::FRIQueryProver;
use crate::{
	fri::{BatchBrakedownOracleProver, BrakedownOracleProver, FRIOracleProver},
	merkle_channel::MerkleIPProverChannel,
};

enum FRIFolderState<P, C, Data = Vec<P>>
where
	P: PackedField,
	Data: Deref<Target = [P]>,
{
	FirstFold(BatchBrakedownFolder<P, C, Data>),
	LaterFolds {
		first_oracle: BatchBrakedownOracleProver<P, C, Data>,
		last_codeword: FieldBuffer<P::Scalar>,
		last_commitment: C,
		round_oracles: Vec<FRIOracleProver<P::Scalar, C>>,
	},
}
/// A stateful prover for the FRI fold phase.
///
/// Fold-round codewords are committed by sending them over a Merkle channel with commitment
/// handle type `C`, matching the channel's `Commitment` associated type.
pub struct FRIFoldProver<'a, F, P, NTT, C, Data = Vec<P>>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	Data: Deref<Target = [P]>,
{
	params: &'a FRIParams<F>,
	ntt: &'a NTT,
	state: Option<FRIFolderState<P, C, Data>>,
	curr_round: usize,
	next_commit_round: Option<usize>,
	unprocessed_challenges: Vec<F>,
}

impl<'a, F, P, NTT, C, Data> FRIFoldProver<'a, F, P, NTT, C, Data>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	NTT: AdditiveNTT<Field = F> + Sync,
	Data: Deref<Target = [P]>,
{
	/// Constructs a new folder for a single committed input oracle.
	pub fn new(
		params: &'a FRIParams<F>,
		ntt: &'a NTT,
		committed_codeword: FieldBuffer<P, Data>,
		commitment: C,
	) -> Self {
		Self::new_batch(params, ntt, vec![(committed_codeword, commitment)])
	}

	/// Constructs a new folder for a batch of committed input oracles.
	///
	/// The input oracles share the Reed-Solomon code but may have differing batch sizes; they are
	/// folded and combined into a single first-round codeword. The codewords must be supplied in
	/// the same order as [`FRIParams::input_oracles`], each with the commitment handle produced
	/// when it was sent over the Merkle channel.
	///
	/// ## Preconditions
	///
	/// * `committed_codewords.len()` must equal `params.input_oracles().len()`.
	/// * Each input oracle's dimension (`rs_code().log_dim() - log_lift`) must be at most
	///   `params.rs_code().log_dim()`.
	/// * Each codeword's length must equal its oracle's Reed-Solomon code length plus its batch
	///   size (`rs_code().log_dim() - log_lift + log_batch_size + log_inv_rate`), and its
	///   commitment's leaf size must be one interleaved coset (`2^log_batch_size` scalars).
	pub fn new_batch(
		params: &'a FRIParams<F>,
		ntt: &'a NTT,
		committed_codewords: Vec<(FieldBuffer<P, Data>, C)>,
	) -> Self {
		let input_oracles = params.input_oracles();
		assert_eq!(
			committed_codewords.len(),
			input_oracles.len(),
			"precondition: committed_codewords.len() must equal params.input_oracles().len()"
		);

		// Each input oracle's Reed-Solomon dimension (`log_dim - log_lift`) must not exceed the
		// first-round (reduced) code dimension; smaller oracles are lifted (padded) to it. This
		// holds whenever `log_lift <= log_dim`, so assert it here rather than trusting the
		// caller.
		let log_dim = params.rs_code().log_dim();
		let log_inv_rate = params.rs_code().log_inv_rate();
		for spec in input_oracles {
			assert!(
				spec.log_lift <= log_dim,
				"precondition: input oracle dimension must not exceed the reduced code dimension"
			);
		}

		let folders = iter::zip(committed_codewords, input_oracles)
			.map(|((codeword, commitment), spec)| {
				// The oracle's own codeword has dimension `log_dim - log_lift`, so its interleaved
				// length is that plus the batch size plus the inverse rate. It is lifted to the
				// common first-round length by duplicating each entry `2^log_lift` times.
				let oracle_log_dim = log_dim - spec.log_lift;
				let expected_log_len = oracle_log_dim + spec.log_batch_size() + log_inv_rate;
				assert_eq!(
					codeword.log_len(),
					expected_log_len,
					"precondition: interleaved codeword length must match the oracle's \
					 Reed-Solomon code length plus its batch size"
				);
				ProxTestFolder {
					log_early_batch_size: spec.log_early_batch_size,
					log_later_batch_size: spec.log_later_batch_size,
					log_lift: spec.log_lift,
					codeword,
					commitment,
				}
			})
			.collect::<Vec<_>>();
		let batch_folder = BatchBrakedownFolder::new(folders, params.rs_code().log_len());

		let next_commit_round = Some(params.log_batch_size());
		Self {
			params,
			ntt,
			state: Some(FRIFolderState::FirstFold(batch_folder)),
			curr_round: 0,
			next_commit_round,
			unprocessed_challenges: Vec::with_capacity(params.rs_code().log_dim()),
		}
	}

	/// Number of fold rounds, including the final fold.
	pub const fn n_rounds(&self) -> usize {
		self.params.n_fold_rounds()
	}

	fn is_commitment_round(&self) -> bool {
		self.next_commit_round
			.is_some_and(|round| round == self.curr_round)
	}

	/// Records the folding challenge for the current round and advances the round counter.
	///
	/// The challenge is buffered, not applied immediately.
	/// Buffered challenges are consumed lazily at the next commit round.
	/// This avoids materializing intermediate folded codewords.
	///
	/// The challenge order is a hard contract, shared with the verifier's fold order.
	/// Feed challenges in the protocol's round order:
	///
	/// 1. the shared mask challenge `gamma`, once, if any oracle is ZK (the inner unbatch round);
	/// 2. the `log_n_oracles` outer batching challenges (the oracle-combine rounds);
	/// 3. one challenge per BaseFold sumcheck round over the combined oracle's variables.
	///
	/// Step 1 is fed up front.
	/// Steps 2 and 3 are sumcheck rounds, interleaved with the fold rounds: one challenge after
	/// each fold, the oracle-index variables first.
	/// The total number of challenges must equal the number of fold rounds.
	pub fn receive_challenge(&mut self, challenge: F) {
		self.unprocessed_challenges.push(challenge);
		self.curr_round += 1;
	}

	/// Executes the next fold round, committing the folded codeword over the channel if this is a
	/// commitment round.
	///
	/// On a commitment round, the folded codeword's Merkle commitment is computed and its root is
	/// written to the channel as an observed message. Call this *after* writing any other messages
	/// belonging to the same round (e.g. sumcheck round coefficients), so the root lands after them
	/// in the transcript.
	///
	/// As a memory efficient optimization, this method may not actually do the folding, but instead
	/// accumulate the folding challenge for processing at a later time. This saves us from storing
	/// intermediate folded codewords.
	pub fn execute_fold_round<Channel, A: Allocator>(
		&mut self,
		channel: &mut Channel,
		compute: &FastCompute<P, A>,
	) where
		Channel: MerkleIPProverChannel<F, Commitment = C>,
	{
		if !self.is_commitment_round() {
			return;
		}

		let state = self
			.state
			.take()
			.expect("state is always Some by struct invariant");

		let new_state = match state {
			FRIFolderState::FirstFold(folder) => {
				let _scope = tracing::debug_span!(
					"FRI Initial Fold",
					log_len = folder.log_len(),
					arity = self.unprocessed_challenges.len()
				)
				.entered();

				// Fold the batch of interleaved codewords that were originally committed into a
				// single codeword with the same block length, and turn them into a batched
				// Brakedown query oracle.
				let challenges = mem::take(&mut self.unprocessed_challenges);
				let (folded_codeword, first_oracle) = folder.fold(&challenges, compute);

				let next_arity = self.params.fold_arities().first().copied();
				let last_commitment = self.commit_round(channel, &folded_codeword, next_arity);

				FRIFolderState::LaterFolds {
					first_oracle,
					last_codeword: folded_codeword,
					last_commitment,
					round_oracles: Vec::with_capacity(self.params.fold_arities().len()),
				}
			}
			FRIFolderState::LaterFolds {
				first_oracle,
				last_codeword,
				last_commitment,
				mut round_oracles,
			} => {
				let _fri_round_scope = tracing::debug_span!(
					"FRI Round Fold",
					log_len = last_codeword.log_len(),
					arity = self.unprocessed_challenges.len()
				)
				.entered();

				// Fold a full codeword committed in the previous FRI round into a codeword with
				// reduced dimension and rate.
				let challenges = mem::take(&mut self.unprocessed_challenges);
				let fri_fold_span = tracing::debug_span!("FRI Fold").entered();
				let folded_codeword = fold_codeword(self.ntt, last_codeword.as_view(), &challenges);
				drop(fri_fold_span);
				// The fold consuming `last_codeword` has arity `challenges.len()`, which is the
				// coset size its commitment was built with.
				let oracle = FRIOracleProver::new(last_codeword, last_commitment, challenges.len());

				let next_arity = self
					.params
					.fold_arities()
					.get(round_oracles.len() + 1)
					.copied();
				let last_commitment = self.commit_round(channel, &folded_codeword, next_arity);

				round_oracles.push(oracle);
				FRIFolderState::LaterFolds {
					first_oracle,
					last_codeword: folded_codeword,
					last_commitment,
					round_oracles,
				}
			}
		};

		self.state = Some(new_state);
	}

	/// Commits a folded codeword over the channel, advancing `next_commit_round` for the next
	/// fold.
	///
	/// The coset (leaf) size is determined by the arity of the *next* fold round, or by the number
	/// of final challenges once there are no more committed rounds (the terminal codeword). The
	/// returned commitment handle owns the committed tree, so the query phase can open it over the
	/// channel later.
	fn commit_round<Channel>(
		&mut self,
		channel: &mut Channel,
		folded_codeword: &FieldBuffer<F>,
		next_arity: Option<usize>,
	) -> C
	where
		Channel: MerkleIPProverChannel<F, Commitment = C>,
	{
		let log_coset_size = next_arity.unwrap_or_else(|| self.params.n_final_challenges());

		let _merkle_tree_span = tracing::debug_span!("Merkle Tree").entered();
		let commitment =
			channel.send_merkle_commitment(folded_codeword.as_view(), 1 << log_coset_size);

		// The next commitment lands `next_arity` rounds after the current one. Once there is no
		// next arity, this is the terminal codeword and no further commitments are made.
		self.next_commit_round = next_arity.map(|arity| self.curr_round + arity);

		commitment
	}

	/// Finalizes the FRI folding process.
	///
	/// This step will process any unprocessed folding challenges to produce the
	/// final folded codeword. Then it will decode this final folded codeword
	/// to get the final message.
	///
	/// This returns the terminal codeword, its commitment handle (for sending it in full over a
	/// Merkle channel), and a query prover instance.
	///
	/// ## Preconditions
	///
	/// * All fold rounds must have been executed (`curr_round == n_rounds()`).
	#[instrument(skip_all, name = "fri::FRIFolder::finalize", level = "debug")]
	#[allow(clippy::type_complexity)]
	pub fn finalize(mut self) -> (FieldBuffer<F>, C, FRIQueryProver<F, P, C, Data>) {
		assert_eq!(
			self.curr_round,
			self.n_rounds(),
			"precondition: all fold rounds must be executed before finalize"
		);

		self.unprocessed_challenges.clear();

		match self
			.state
			.take()
			.expect("state is always Some by struct invariant")
		{
			// The final fold round produced the terminal codeword and committed the prior one, so
			// the state is always `LaterFolds` once `curr_round` reaches `n_rounds`. The
			// terminal codeword is sent in full and therefore is not wrapped in a query oracle.
			FRIFolderState::LaterFolds {
				first_oracle,
				last_codeword,
				last_commitment,
				round_oracles,
			} => {
				let query_prover = FRIQueryProver::new(first_oracle, round_oracles);
				(last_codeword, last_commitment, query_prover)
			}
			// The first fold fires at `curr_round == log_batch_size <= n_rounds` and
			// `execute_fold_round` runs every round, so the first fold always precedes `finalize`.
			FRIFolderState::FirstFold(_) => {
				unreachable!("the first fold always runs before curr_round reaches n_rounds")
			}
		}
	}

	/// Runs the FRI query phase over the channel.
	///
	/// Samples the query indices, sends the per-oracle batched query openings, and sends the
	/// terminal codeword in full.
	///
	/// ## Preconditions
	///
	/// * All fold rounds must have been executed (`curr_round == n_rounds()`).
	pub fn finish_proof<Channel>(self, channel: &mut Channel)
	where
		Channel: MerkleIPProverChannel<F, Commitment = C>,
	{
		let n_test_queries = self.params.n_test_queries();
		let index_bits = self.params.index_bits();
		let (terminate_codeword, terminal_commitment, query_prover) = self.finalize();

		// Sample all query indices before sending the (per-oracle batched) query openings. The
		// decommitment advice is not absorbed by the challenger, so this matches the verifier
		// sampling all indices up front.
		let indices = (0..n_test_queries)
			.map(|_| channel.sample_bits(index_bits))
			.collect::<Vec<_>>();

		// Send the per-oracle batched query openings, then the terminal codeword in full.
		query_prover.prove_queries(&indices, channel);
		channel.send_committed_vector(&terminal_commitment, terminate_codeword.as_view());
	}
}

/// FRI-fold the codeword using the given challenges.
///
/// ## Arguments
///
/// * `ntt` - the NTT instance, used to look up the twiddle values.
/// * `codeword` - an interleaved codeword.
/// * `challenges` - the folding challenges. The length must be at least `log_batch_size`.
/// * `log_len` - the binary logarithm of the code length.
///
/// See [DP24], Def. 3.6 and Lemma 3.9 for more details.
///
/// [DP24]: <https://eprint.iacr.org/2024/504>
#[instrument(skip_all, level = "debug")]
fn fold_codeword<F, NTT>(ntt: &NTT, codeword: FieldSlice<'_, F>, challenges: &[F]) -> FieldBuffer<F>
where
	F: BinaryField,
	NTT: AdditiveNTT<Field = F> + Sync,
{
	let log_len = codeword.log_len();
	assert!(challenges.len() <= log_len);

	let folded_log_len = log_len - challenges.len();

	// For each coset of size `2^chunk_size` in the codeword, fold it with the folding challenges.
	let chunk_size = 1 << challenges.len();
	let values: Vec<F> = codeword
		.par_chunks(challenges.len())
		.enumerate()
		.map_init(
			|| vec![F::default(); chunk_size],
			|scratch_buffer, (i, chunk)| {
				scratch_buffer.copy_from_slice(chunk.as_ref());
				fold_chunk(ntt, log_len, i, scratch_buffer, challenges)
			},
		)
		.collect();
	FieldBuffer::new(folded_log_len, values)
}

pub struct ProxTestFolder<P: PackedField, C, Data: Deref<Target = [P]> = Vec<P>> {
	/// log2 the number of *early* batch-fold challenges this oracle's interleaving folds with
	/// (sampled before the outer oracle-combine challenges). The oracle folds with the
	/// `log_early_batch_size`-length suffix of the early challenges.
	log_early_batch_size: usize,
	/// log2 the number of *later* batch-fold challenges this oracle's interleaving folds with
	/// (sampled after the outer oracle-combine challenges). The oracle folds with the
	/// `log_later_batch_size`-length suffix of the later challenges.
	log_later_batch_size: usize,
	/// log2 the lift factor (oracle padding): how many times each folded codeword entry is
	/// duplicated to reach the common first-round length. Zero when no lifting is needed.
	log_lift: usize,
	codeword: FieldBuffer<P, Data>,
	commitment: C,
}

impl<P: PackedField, C, Data: Deref<Target = [P]>> ProxTestFolder<P, C, Data> {
	/// The total interleave batch size, `log_early_batch_size + log_later_batch_size`.
	const fn log_batch_size(&self) -> usize {
		self.log_early_batch_size + self.log_later_batch_size
	}

	pub const fn log_folded_len(&self) -> usize {
		self.codeword.log_len() - self.log_batch_size()
	}
}

/// Folds and commits a batch of interleaved codewords that share a folded length.
///
/// Each [`ProxTestFolder`] is committed separately and folds (by the same challenges) to a codeword
/// of the common length `codeword.log_len() - log_batch_size`. The folded codewords are summed into
/// a single codeword that continues through the FRI rounds, and the per-commitment
/// [`BrakedownOracleProver`]s are bundled into a [`BatchBrakedownOracleProver`].
pub struct BatchBrakedownFolder<P: PackedField, C, Data: Deref<Target = [P]> = Vec<P>> {
	log_code_len: usize,
	folders: Vec<ProxTestFolder<P, C, Data>>,
}

impl<F: Field, P: PackedField<Scalar = F>, C, Data: Deref<Target = [P]>>
	BatchBrakedownFolder<P, C, Data>
{
	/// Constructs a batch folder from one or more interleaved-codeword folders.
	///
	/// `log_code_len` is the common (first-round) codeword length the folders combine into. Each
	/// folder's own folded length must not exceed it; folders that fall short are lifted (their
	/// folded codewords duplicated) up to `log_code_len` during [`Self::fold`].
	pub fn new(folders: Vec<ProxTestFolder<P, C, Data>>, log_code_len: usize) -> Self {
		assert!(!folders.is_empty()); // precondition
		for folder in &folders {
			assert!(folder.log_folded_len() <= log_code_len);
		}
		Self {
			log_code_len,
			folders,
		}
	}

	/// Log2 length of the (interleaved) codewords being folded.
	fn log_len(&self) -> usize {
		let max_folder_log_len = self
			.folders
			.iter()
			.map(|folder| folder.codeword.log_len())
			.max()
			.expect("folders is not empty by struct invariant");
		let log_folders = log2_ceil_usize(self.folders.len());
		max_folder_log_len + log_folders
	}

	pub fn fold<A: Allocator>(
		self,
		challenges: &[F],
		compute: &FastCompute<P, A>,
	) -> (FieldBuffer<F>, BatchBrakedownOracleProver<P, C, Data>)
	where
		F: BinaryField,
	{
		// The first-fold challenge slice is `[early ++ outer ++ later]`: `max_early` early
		// within-oracle batch challenges, then `log_n_oracles` outer oracle-combine challenges,
		// then `max_later` later within-oracle batch challenges.
		let max_early = self
			.folders
			.iter()
			.map(|folder| folder.log_early_batch_size)
			.max()
			.expect("folders is not empty by struct invariant");
		let max_later = self
			.folders
			.iter()
			.map(|folder| folder.log_later_batch_size)
			.max()
			.expect("folders is not empty by struct invariant");
		let log_n_oracles = log2_ceil_usize(self.folders.len());

		let early_challenges = &challenges[..max_early];
		let outer_challenges = &challenges[max_early..max_early + log_n_oracles];
		let later_challenges = &challenges[max_early + log_n_oracles..];
		let outer_tensor = compute.exec(compute.tensor_expand(outer_challenges));

		// The combined codeword is the largest buffer of the fold phase.
		// It starts uninitialized, and the first oracle writes it rather than adding into it.
		// Adding to zero is a copy, so a zeroed buffer would cost a fill of the whole buffer.
		// It would also cost a read of everything that fill had just written.
		let code_len = 1 << self.log_code_len;
		let mut values = Vec::<F>::with_capacity(code_len);
		let mut oracles = Vec::with_capacity(self.folders.len());

		for (index, (folder, scalar)) in
			iter::zip(self.folders, outer_tensor.iter_scalars()).enumerate()
		{
			let ProxTestFolder {
				log_early_batch_size,
				log_later_batch_size,
				log_lift,
				codeword,
				commitment,
			} = folder;
			let log_batch_size = log_early_batch_size + log_later_batch_size;

			// This oracle folds its interleaving with `early_window ++ later_window`, where each
			// window is the suffix of its group. An oracle is purely early (ZK) or purely later
			// (non-ZK), so in practice one window is empty, but the concatenation is general.
			let early_window = &early_challenges[max_early - log_early_batch_size..];
			let later_window = &later_challenges[max_later - log_later_batch_size..];
			let fold_challenges: Vec<F> =
				early_window.iter().chain(later_window).copied().collect();

			// Fold the outer-challenge tensor value into the inner folding tensor so that every
			// folded entry comes out already scaled by `scalar`. This replaces one scaling mul per
			// (lifted) output entry with a single pass over the `2^log_batch_size`-element tensor.
			// A single oracle carries no outer challenges, so its entry is one.
			// The pass is then a multiply by one at every element, and is skipped.
			let mut tensor = compute.exec(compute.tensor_expand(&fold_challenges));
			if scalar != F::ONE {
				let scalar_broadcast = P::broadcast(scalar);
				for packed in tensor.as_mut() {
					*packed *= scalar_broadcast;
				}
			}

			// Fold each `2^log_batch_size`-element interleaved chunk into a single scaled value via
			// an inner product with the (pre-scaled) tensor, landing it directly in the folded
			// entry's `2^log_lift` contiguous copies in the combined codeword (the Reed-Solomon
			// codeword duplication identity: `combined[j] += folded[j >> log_lift]`).
			// No temporary buffer; `1 << log_lift` is `1` when there is no lifting.
			let tensor_view = tensor.as_view();
			if index == 0 {
				values.spare_capacity_mut()[..code_len]
					.par_chunks_mut(1 << log_lift)
					.zip(codeword.par_chunks(log_batch_size))
					.for_each(|(copies, chunk)| {
						let value = inner_product_buffers(&chunk, &tensor_view);
						for acc in copies {
							acc.write(value);
						}
					});
				// Pairing two chunk iterators stops at the shorter one.
				// So every slot is written only when the two sides hold equally many chunks.
				debug_assert_eq!(
					code_len >> log_lift,
					1 << (codeword.log_len() - log_batch_size),
					"the folded codeword must hold one entry per lifted output chunk"
				);
				// SAFETY: the chunks partition the slots, and each writes all of its own.
				// The counts above are equal, so the loop wrote every one of them.
				unsafe { values.set_len(code_len) };
			} else {
				values
					.par_chunks_mut(1 << log_lift)
					.zip(codeword.par_chunks(log_batch_size))
					.for_each(|(copies, chunk)| {
						let value = inner_product_buffers(&chunk, &tensor_view);
						for acc in copies {
							*acc += value;
						}
					});
			}

			oracles.push(BrakedownOracleProver::new(codeword, commitment, log_lift));
		}

		let combined_codeword = FieldBuffer::new(self.log_code_len, values);
		(combined_codeword, BatchBrakedownOracleProver::new(oracles))
	}
}

#[cfg(test)]
mod tests {
	use binius_field::Ghash128b as B128;
	use binius_math::{
		BinarySubspace,
		multilinear::eq::eq_ind_partial_eval,
		ntt::{NeighborsLastReference, domain_context::GenericOnTheFly},
		test_utils::{random_field_buffer, random_scalars},
	};
	use proptest::prelude::*;
	use rand::prelude::*;

	use super::*;

	proptest! {
		#[test]
		fn test_fri_compatible_ntt_domains(log_dim in 0..8usize, arity in 0..4usize) {
			test_help_fri_compatible_ntt_domains(log_dim, arity);
		}
	}

	fn test_help_fri_compatible_ntt_domains(log_dim: usize, arity: usize) {
		let subspace = BinarySubspace::with_dim(32);
		let domain_context = GenericOnTheFly::generate_from_subspace(&subspace);
		let ntt = NeighborsLastReference { domain_context };

		let mut rng = StdRng::seed_from_u64(0);
		let msg = random_field_buffer(&mut rng, log_dim + arity);
		let challenges = random_scalars(&mut rng, arity);

		let query = eq_ind_partial_eval::<B128>(&challenges);

		// Fold the message using regular folding: combine the low `arity` columns of each row
		// with the eq tensor of the challenges (a partial evaluation of each row at the point).
		let folded_vals: Vec<B128> = msg
			.chunks(arity)
			.map(|row| inner_product_buffers(&row, &query))
			.collect();
		let mut folded_msg = FieldBuffer::new(log_dim, folded_vals);
		assert_eq!(folded_msg.log_len(), log_dim);

		// Encode the message over the large domain.
		let mut codeword = msg;
		ntt.forward_transform(codeword.as_mut_view(), 0, 0);

		// Fold the encoded message using FRI folding.
		let folded_codeword = fold_codeword(&ntt, codeword.as_view(), &challenges);

		// Encode the folded message.
		ntt.forward_transform(folded_msg.as_mut_view(), 0, 0);

		// Check that folding and encoding commute.
		assert_eq!(folded_codeword, folded_msg);
	}
}

// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

//! The constraint reduction shared by the single-instance and batched Binius64 verifiers.
//!
//! One circuit, and `2^k` instances of one circuit, reduce the same way. The instance count joins
//! every row count, instance index low, constraint index high. One circuit is the batch with
//! `k = 0`.
//!
//! The BitAnd sumcheck carries the IntMul and BinMul operand claims, each zero-padded on its high
//! end. So it ends at one point, and every operation is claimed at a prefix of it:
//!
//! ```text
//! r_rho      the instance, shared by every operation
//! r_x_star   the constraint; each operation reads the prefix its row count spans
//! ```
//!
//! The shift reduction takes every operation at the same constraint point `r_x`, its matrix padded
//! with empty rows, so each claim is scaled up from its prefix to the whole point first.

use std::{iter, slice};

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment},
	word::Word,
};
use binius_field::{BinaryField, ExtensionField, FieldOps, Rijndael8b as B8};
use binius_iop::channel::IOPVerifierChannel;
use binius_ip::{
	channel::{IPVerifierChannel, WordIPVerifierChannel},
	sumcheck::{SumcheckOutput, verify as verify_sumcheck},
};
use binius_math::{
	BinarySubspace,
	multilinear::{eq::eq_ind_zero, evaluate::evaluate_inplace_scalars},
	univariate::EvaluationDomain,
};
use binius_utils::checked_arithmetics::log2_ceil_usize;
use itertools::chain;

use crate::{
	Error,
	config::{B1, B128, LOG_WORDS_PER_ELEM, PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES},
	protocols::{
		binmul::{BinMulOutput, verify as verify_binmul_reduction},
		bitand::{AndCheckOutput, UnivariateSkipOutput, verify_univariate_skip},
		intmul::{IntMulOutput, verify as verify_intmul_reduction},
		rerand::{self, OperandClaims, RerandOutput},
		zero,
	},
	ring_switch::{self, RingSwitchVerifyOutput, eval_rs_eq},
};

pub const ZERO_ARITY: usize = 1;
pub const BITAND_ARITY: usize = 3;
pub const INTMUL_ARITY: usize = 4;
pub const BINMUL_ARITY: usize = 6;

/// Each operation's operand arity, in the order the shift reduction's operand columns run.
///
/// The shift reduction's operand claims are one flat slice, holding each operation's run of this
/// many evaluations in this order: `[zero, bitand, intmul, binmul]`.
pub const OPERATION_ARITIES: [usize; 4] = [ZERO_ARITY, BITAND_ARITY, INTMUL_ARITY, BINMUL_ARITY];

/// The base-2 logarithm of the operand axis: the operand columns, padded to a power of two.
pub const LOG_OPERANDS: usize =
	log2_ceil_usize(ZERO_ARITY + BITAND_ARITY + INTMUL_ARITY + BINMUL_ARITY);

/// Each operation's row-variable count, in `[zero, bitand, intmul, binmul]` order.
///
/// An empty constraint array reads as zero variables.
fn log_rows(cs: &ConstraintSystem) -> [usize; 4] {
	[
		cs.log_zero_constraints(),
		cs.log_and_constraints(),
		cs.log_imul_constraints(),
		cs.log_bmul_constraints(),
	]
	.map(|log_rows| log_rows.unwrap_or(0))
}

/// The length of the constraint point `r_x`: the widest operation's row-variable count.
///
/// Every operation matrix is padded with empty rows up to `2^log_constraint_point(cs)` rows.
pub fn log_constraint_point(cs: &ConstraintSystem) -> usize {
	log_rows(cs).into_iter().max().unwrap_or(0)
}

/// Each operation's padding factor at the constraint point `r_x`, in `[zero, bitand, intmul,
/// binmul]` order.
///
/// The constraint reductions claim an operation of `2^n` rows at the prefix `r_x[..n]`. Its matrix,
/// padded with empty rows up to the length of `r_x`, evaluates at `r_x` to that claim times
/// `eq(0, r_x[n..])`: a padding row carries no operand term. Scaled by its factor, every
/// operation's claim is at the same full point, so one expansion of `r_x` serves them all.
///
/// # Soundness
///
/// A factor is zero only with negligible probability. A nonzero factor scales the claim and the
/// multilinear it is about by the same unit, which is a bijection.
///
/// # Preconditions
///
/// * `r_x` has [`log_constraint_point`] coordinates.
pub fn padding_scales<E: FieldOps>(cs: &ConstraintSystem, r_x: &[E]) -> [E; 4] {
	assert_eq!(r_x.len(), log_constraint_point(cs)); // precondition

	// The suffix products of the single-coordinate factors: `eq(0, r_x[n..])` at index `n`.
	let mut suffix_scales = iter::once(E::one())
		.chain(r_x.iter().rev().scan(E::one(), |scale, r_x_i| {
			*scale = scale.clone() * eq_ind_zero(slice::from_ref(r_x_i));
			Some(scale.clone())
		}))
		.collect::<Vec<_>>();
	suffix_scales.reverse();
	log_rows(cs).map(|log_rows| suffix_scales[log_rows].clone())
}

/// What [`reduce_constraints`] leaves for the caller: every operation's operand claims, all at one
/// constraint point, for the shift reduction to take.
#[derive(Debug)]
pub struct ReductionOutput<F> {
	/// The instance point every operation is claimed at.
	///
	/// Empty for a single circuit.
	pub r_rho: Vec<F>,
	/// The constraint point every operation is claimed at, its matrix padded with empty rows.
	///
	/// It has [`log_constraint_point`] coordinates.
	pub r_x: Vec<F>,
	/// The univariate challenge folding the bit axis, shared by every operation.
	pub z_challenge: F,
	/// One evaluation per operand column, the four operations' runs in [`OPERATION_ARITIES`]
	/// order.
	pub operand_claims: Vec<F>,
}

/// Reduces every constraint of `2^log_instances` instances to operand claims at one point.
///
/// The reductions run in this order, and the order is load-bearing:
///
/// ```text
/// IntMul -> BinMul -> BitAnd -> Zero
/// ```
///
/// The caller then runs the shift reduction on the operand claims, reads the public segment's
/// evaluation with [`verify_public_eval`], and closes the shift with
/// [`shift::check_eval`](crate::protocols::shift::check_eval).
///
/// # Arguments
///
/// - `cs`: the single-instance constraint system every instance satisfies.
/// - `log_instances`: the base-2 logarithm of the instance count, 0 for a single circuit.
/// - `channel`: the verifier channel that reads messages and redraws Fiat-Shamir challenges.
///
/// # Errors
///
/// Returns an error if any reduction's sumcheck fails.
///
/// # Soundness
///
/// IntMul and BinMul must run *before* BitAnd.
/// BitAnd draws the univariate challenge that collapses their per-bit operand evaluations.
/// Committing those evaluations first stops a prover choosing them as a function of it.
///
/// Do not reorder these, and keep the same order in the prover.
pub fn reduce_constraints<Channel>(
	cs: &ConstraintSystem,
	log_instances: usize,
	channel: &mut Channel,
) -> Result<ReductionOutput<Channel::Elem>, Error>
where
	Channel: IOPVerifierChannel<B128>,
	Channel::Elem: FieldOps<Scalar = B128> + From<B128>,
{
	// The AND-check's univariate-skip domain spans one dimension above the 64-bit word.
	let andcheck_domain = BinarySubspace::<B8>::default()
		.isomorphic::<B128>()
		.reduce_dim(Word::LOG_BITS + 1);

	// The multiplication columns span every instance's constraints.
	// So each check runs over `log_instances` more row variables than one instance has.
	let intmul_output = match cs.log_imul_constraints() {
		Some(log_n_imul) => {
			let _guard = tracing::info_span!(
				"[phase] Verify IntMul Reduction",
				phase = "verify_intmul_reduction",
				perfetto_category = "phase",
				n_constraints = cs.n_imul_constraints()
			)
			.entered();
			Some(verify_intmul_reduction::<B128, _>(log_instances + log_n_imul, channel)?)
		}
		// An empty IMUL set skips the reduction entirely, reading nothing from the transcript.
		// The prover carries the identical guard, so the two stay in sync.
		None => None,
	};

	let binmul_output = match cs.log_bmul_constraints() {
		Some(log_n_bmul) => {
			let _guard = tracing::info_span!(
				"[phase] Verify BinMul Reduction",
				phase = "verify_binmul_reduction",
				perfetto_category = "phase",
				n_constraints = cs.n_bmul_constraints()
			)
			.entered();
			Some(verify_binmul_reduction::<B128, _>(log_instances + log_n_bmul, channel)?)
		}
		None => None,
	};

	// The BitAnd sumcheck carries the multiplications' per-bit operand claims, IntMul first.
	let operands = [
		intmul_output.as_ref().map(IntMulOutput::operand_claims),
		binmul_output.as_ref().map(BinMulOutput::operand_claims),
	]
	.into_iter()
	.flatten()
	.collect::<Vec<_>>();

	// The BitAnd check has no skip branch: an empty AND set still reduces, over the single all-zero
	// padding row, so `None` is zero constraint variables.
	let log_n_and = cs.log_and_constraints().unwrap_or(0);
	let AndCheckOutput {
		z_challenge,
		rerand: RerandOutput {
			eval_point,
			bitand_evals,
			operand_evals,
		},
	} = {
		let _guard = tracing::info_span!(
			"[phase] Verify BitAnd Reduction",
			phase = "verify_bitand_reduction",
			perfetto_category = "phase",
			n_constraints = cs.n_and_constraints()
		)
		.entered();
		verify_bitand_reduction(log_instances + log_n_and, &andcheck_domain, &operands, channel)?
	};

	// The sumcheck's point is `r_rho || r_x_star`: the instance index low, the constraint index
	// high. `r_x_star` spans the widest AND, IMUL and BMUL set.
	let (r_rho, r_x_star) = eval_point.split_at(log_instances);

	// The Zero reduction reads nothing and runs no sumcheck.
	// A ZERO constraint is linear, so its oblong form vanishing at one unpredictable point
	// certifies it.
	//
	// A ZERO array vanishes identically, so its claim is zero at any point. A ZERO set wider than
	// the rest extends `r_x_star` with fresh challenges, and the prover draws the same extension
	// at the same place. The result is the one constraint point `r_x` every operation is claimed at
	// a prefix of.
	let log_n_zero = cs.log_zero_constraints().unwrap_or(0);
	let r_x_len = r_x_star.len().max(log_n_zero);
	let r_x = zero::reduction_point(r_x_star, r_x_len, || channel.sample());

	// The four operations' operand claims, one per column in [`OPERATION_ARITIES`] order. Each is
	// scaled by its padding factor, which lifts it from its prefix of `r_x` to its padded matrix at
	// the whole point.
	let [_, bitand_scale, intmul_scale, binmul_scale] = padding_scales(cs, &r_x);
	let mut operand_evals = operand_evals.into_iter();
	let operand_claims = [
		vec![Channel::Elem::zero(); ZERO_ARITY],
		bitand_evals
			.map(|eval| eval * bitand_scale.clone())
			.to_vec(),
		absent_or_claimed::<_, INTMUL_ARITY>(
			cs.log_imul_constraints(),
			&intmul_scale,
			&mut operand_evals,
		),
		absent_or_claimed::<_, BINMUL_ARITY>(
			cs.log_bmul_constraints(),
			&binmul_scale,
			&mut operand_evals,
		),
	]
	.concat();
	debug_assert_eq!(operand_claims.len(), OPERATION_ARITIES.iter().sum::<usize>());

	Ok(ReductionOutput {
		r_rho: r_rho.to_vec(),
		r_x,
		z_challenge,
		operand_claims,
	})
}

/// Reads the public segment's evaluation and reduces it onto the segment's packed form.
///
/// The shift closes over the public segment as a bit matrix: its multilinear is claimed at `r_j`
/// over the bit within a word and the low coordinates of `r_y` over the word index. Evaluating
/// that here would cost the verifier the bits of every public word. So the prover states the
/// evaluation instead, and it is reduced in two steps:
///
/// 1. a ring-switch onto the packed segment — two words to a field element — leaving the claim
///    `sum_x P(x) A(x)` against the ring-switching indicator;
/// 2. a sumcheck over the packed segment's own variables, leaving one evaluation of each factor.
///
/// Nothing here is committed, so the verifier finishes on its own, with field arithmetic and no
/// word bits: it evaluates the packed segment's multilinear from the words it holds, and the
/// indicator from its succinct formula.
///
/// The reduction stands on its own, sharing nothing with the trace's: that one ends in a committed
/// opening, this one in two evaluations the verifier computes from values it already has.
///
/// # Returns
///
/// The public segment over the shift's whole index space, which is what
/// [`shift::check_eval`](crate::protocols::shift::check_eval) reconstructs the trace evaluation
/// from: the claim scaled by the eq-zero factors of the word-index coordinates above the segment's
/// span.
///
/// # Preconditions
///
/// * `r_y` must have at least as many coordinates as the packed segment spans words
///
/// # Errors
///
/// Returns an error if the ring-switch, the sumcheck, or its final check against the public words
/// fails.
pub fn verify_public_eval<Channel>(
	cs: &ConstraintSystem,
	inout: InoutSegment,
	public: &[Channel::Word],
	r_j: &[Channel::Elem],
	r_y: &[Channel::Elem],
	channel: &mut Channel,
) -> Result<Channel::Elem, Error>
where
	Channel: WordIPVerifierChannel<B128>,
	Channel::Elem: FieldOps<Scalar = B128> + From<B128>,
{
	// The claim is over the packed segment, so it spans whole field elements: a segment shorter
	// than one still spans one, reading the words past its end as zero.
	let log_public_elems = cs
		.log_public_words(inout)
		.saturating_sub(LOG_WORDS_PER_ELEM);
	let log_packed_words = log_public_elems + LOG_WORDS_PER_ELEM;

	// The claimed evaluation's point: the bit within a word, then the words the segment spans.
	let eval_point = [r_j, &r_y[..log_packed_words]].concat();

	let public_eval = channel.recv_one()?;
	let RingSwitchVerifyOutput {
		eq_r_double_prime,
		sumcheck_claim,
	} = ring_switch::verify(public_eval.clone(), &eval_point, channel)?;

	// Reduce the ring-switched claim to one evaluation of each factor.
	let SumcheckOutput {
		eval,
		challenges: mut r_public,
	} = verify_sumcheck(log_public_elems, 2, sumcheck_claim, channel)?;
	r_public.reverse();

	// Close it out against the two factors, both of which the verifier computes: the packed
	// segment's multilinear, over the words it already holds, and the ring-switching indicator.
	let log_packing = <B128 as ExtensionField<B1>>::LOG_DEGREE;
	let packed_public = channel
		.pack_words(public)
		.into_iter()
		// The words past the segment's end read as zero, so the elements past its packed length do
		// too, up to the power-of-two span the sumcheck ran over.
		.chain(iter::repeat_with(Channel::Elem::zero))
		.take(1 << log_public_elems)
		.collect::<Vec<_>>();
	let packed_eval = evaluate_inplace_scalars(packed_public, &r_public);
	let rs_eq_eval =
		eval_rs_eq(1 << r_public.len(), &eval_point[log_packing..], &r_public, &eq_r_double_prime);
	channel.assert_zero(packed_eval * rs_eq_eval - eval)?;

	// Extend the claim from the segment's own span to the shift's whole word-index space. Every
	// word above the segment is zero, so each extra coordinate contributes its eq-zero factor.
	Ok(eq_ind_zero(&r_y[log_packed_words..]) * public_eval)
}

/// An operation's operand evaluations scaled by its padding factor, or zeros when it is absent.
///
/// A present operation takes its `ARITY` evaluations off the front of `evals`.
/// An absent operation has an empty constraint set, so the shift finds no key naming it.
/// Its zero claim therefore contributes nothing.
fn absent_or_claimed<F: FieldOps, const ARITY: usize>(
	log_n_constraints: Option<usize>,
	scale: &F,
	evals: impl Iterator<Item = F>,
) -> Vec<F> {
	match log_n_constraints {
		Some(_) => evals.take(ARITY).map(|eval| eval * scale.clone()).collect(),
		None => vec![F::zero(); ARITY],
	}
}

/// Verifies the batched BitAnd check: `A & B == C` on every row.
///
/// This is the univariate-skip zerocheck of `A(Z, X) * B(Z, X) - C(Z, X) == 0` for all rows
/// `(Z, X)`, where `Z` is the bit index within a 64-bit word and `X` is the row index. Its
/// multilinear rounds are one sumcheck with the operand-column MLE-checks of `operands`; see
/// [`rerand`].
///
/// # Arguments
///
/// - `log_constraint_count`: base-2 logarithm of the row count — the operand column length, which
///   the prover zero-pads up to a power of two. The single-instance verifier passes `ceil(log2(n))`
///   for `n` AND constraints; the batched chip verifier adds its log instance count, since one row
///   there is an (instance, constraint) pair.
/// - `eval_domain`: the univariate-skip domain, one dimension above the 64-bit word, already lifted
///   to `F`. The caller passes it so it matches the shift reduction's domain by construction.
/// - `operands`: the multiplication reductions' per-bit operand claims. They must be in the
///   transcript before this runs, since it draws the challenge that folds them.
/// - `channel`: the verifier channel that reads messages and redraws Fiat-Shamir challenges.
///
/// # Errors
///
/// Returns an error if any sumcheck round message or the final consistency check fails.
pub fn verify_bitand_reduction<F, C>(
	log_constraint_count: usize,
	eval_domain: &BinarySubspace<F>,
	operands: &[OperandClaims<'_, C::Elem>],
	channel: &mut C,
) -> Result<AndCheckOutput<C::Elem>, Error>
where
	F: BinaryField + From<B8>,
	C: IPVerifierChannel<F>,
	// Used to make deterministic basis challenges symbolic
	C::Elem: From<F>,
{
	let small_field_zerocheck_challenges = PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES
		.into_iter()
		.take(log_constraint_count)
		.map(|b8_val| C::Elem::from(F::from(b8_val)))
		.collect::<Vec<_>>();

	let big_field_zerocheck_challenges =
		channel.sample_many(log_constraint_count - small_field_zerocheck_challenges.len());

	let zerocheck_challenges =
		chain!(small_field_zerocheck_challenges, big_field_zerocheck_challenges)
			.collect::<Vec<_>>();

	let UnivariateSkipOutput { z_challenge, claim } = verify_univariate_skip(channel, eval_domain)?;
	// The operand columns fold over the 64-point domain: the skip domain less its top dimension.
	let lagrange = eval_domain
		.reduce_dim(Word::LOG_BITS)
		.lagrange_evals(&z_challenge);
	let rerand = rerand::verify(&zerocheck_challenges, claim, &lagrange, operands, channel)?;
	Ok(AndCheckOutput {
		z_challenge,
		rerand,
	})
}

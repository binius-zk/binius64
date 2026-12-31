// Copyright 2026 The Binius Developers

//! A [`MleCheckProver`] implementation built on [`Compute`].
//!
//! Columns are stored as [`Column`]s on a backend and claims are evaluated together in a single
//! [`Compute::fold_pair_map_reduce`] pass over [`BoundComposition`]s.
//!
//! Each round executes one [`Compute::fold_pair_map_reduce`] and one [`Compute::exec`].
//! [`MleCheckProver::fold`] only records the challenge; the next `execute` applies it inside the
//! fused round op, and `finish` applies the final challenge via [`Compute::fold_highest_var`] and
//! [`Compute::to_host`]. Equality-indicator weighting is delegated to the backend via `eq_point`.

use std::iter;

use binius_field::BinaryField;
use binius_ip::sumcheck::RoundCoeffs;
use binius_ip_prover::sumcheck::{
	common::MleCheckProver, round_evals::RoundEvals, round_state::RoundState,
};

use crate::{BoundComposition, Column, Compute, sumcheck::read_folded};

/// An MLE-check prover for several claims at one point, over the columns of one backend.
///
/// Each claim pairs its claimed evaluation with a [`BoundComposition`] naming the columns it
/// reads. Columns bind the highest variable first, like the verifier expects.
pub struct ComputeMleCheckProver<'a, F: BinaryField, C: Compute<F>> {
	compute: &'a C,
	cols: Vec<Column<C::FieldVec, C::FieldSlice<'a>>>,
	compositions: Vec<BoundComposition>,
	/// Per claim: its claim, or the round polynomial awaiting `fold`.
	states: Vec<RoundState<RoundCoeffs<F>, F>>,
	point: Vec<F>,
	n_vars: usize,
	/// A fold the columns have not seen: the next round's fused op applies it.
	challenge: Option<F>,
}

impl<'a, F: BinaryField, C: Compute<F>> ComputeMleCheckProver<'a, F, C> {
	/// Creates a prover for `claims` at `point`. Every column must have `point.len()` variables.
	pub fn new(
		compute: &'a C,
		cols: Vec<Column<C::FieldVec, C::FieldSlice<'a>>>,
		claims: Vec<(F, BoundComposition)>,
		point: Vec<F>,
	) -> Self {
		let (claims, compositions): (Vec<_>, Vec<_>) = claims.into_iter().unzip();
		Self {
			compute,
			cols,
			compositions,
			states: claims.into_iter().map(RoundState::Claim).collect(),
			n_vars: point.len(),
			point,
			challenge: None,
		}
	}
}

impl<F: BinaryField, C: Compute<F>> MleCheckProver<F> for ComputeMleCheckProver<'_, F, C> {
	fn n_vars(&self) -> usize {
		self.n_vars
	}

	fn execute(&mut self) -> Vec<RoundCoeffs<F>> {
		let n = self.n_vars;
		assert!(n > 0);
		// The highest remaining coordinate is this round's `alpha`: left out of the eq weights.
		let alpha = self.point[n - 1];
		let round = self.compute.fold_pair_map_reduce(
			&mut self.cols,
			self.challenge.take(),
			Some(&self.point[..n - 1]),
			&self.compositions,
		);
		let evals = self.compute.exec(round);
		iter::zip(&mut self.states, evals)
			.map(|(state, slots)| {
				let claim = *state.claim();
				let coeffs = match slots.as_slice() {
					&[y1] => RoundEvals([y1]).interpolate_eq(claim, alpha),
					&[y1, y_inf] => RoundEvals([y1, y_inf]).interpolate_eq(claim, alpha),
					other => unreachable!(
						"supported compositions have degree 1 or 2, got {}",
						other.len()
					),
				};
				*state = RoundState::Coeffs(coeffs.clone());
				coeffs
			})
			.collect()
	}

	fn fold(&mut self, challenge: F) {
		assert!(self.challenge.is_none(), "fold called twice without an intervening execute");
		for state in &mut self.states {
			*state = RoundState::Claim(state.coeffs().evaluate(&challenge));
		}
		self.challenge = Some(challenge);
		self.n_vars -= 1;
	}

	fn finish(self) -> Vec<F> {
		let r = self.challenge.expect("finish called before any fold");
		read_folded(self.compute, self.cols, r)
	}

	fn eval_point(&self) -> &[F] {
		&self.point[..self.n_vars]
	}
}

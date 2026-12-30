// Copyright 2026 The Binius Developers

//! The mini-prover: a sumcheck driver written once, generic over [`Compute`].
//!
//! Rounds bind the highest variable first, matching `binius_ip::sumcheck::verify`.

use binius_field::BinaryField;
use binius_ip::sumcheck::RoundCoeffs;
use binius_ip_prover::sumcheck::round_evals::RoundEvals;
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};

use crate::{BoundComposition, Column, Composition, Compute};

/// Proves `sum_x comp(cols(x)) = claim` over `n_vars` variables.
///
/// Each round is ONE `exec`: it folds the columns with the previous challenge and evaluates the
/// next round polynomial in the same pipeline. A final `exec` folds with the last challenge and
/// downloads the column evaluations.
///
/// Returns the challenges (highest variable first) and the final evaluation of every column.
pub fn prove<F, C, Ch>(
	compute: &C,
	comp: Composition,
	n_vars: usize,
	cols: Vec<C::FieldVec>,
	claim: F,
	transcript: &mut ProverTranscript<Ch>,
) -> (Vec<F>, Vec<F>)
where
	F: BinaryField,
	C: Compute<F>,
	Ch: Challenger,
{
	assert!(n_vars > 0);
	let mut cols: Vec<_> = cols.into_iter().map(Column::Owned).collect();
	let bound = [BoundComposition::new(
		comp,
		(0..comp.n_in()).collect::<Vec<_>>(),
	)];
	let mut sum = claim;
	let mut challenges = Vec::with_capacity(n_vars);

	for _ in 0..n_vars {
		let round =
			compute.fold_pair_map_reduce(&mut cols, challenges.last().copied(), None, &bound);
		let [evals]: [Vec<F>; 1] = compute
			.exec(round)
			.try_into()
			.expect("one composition produces one eval vector");

		let coeffs = match evals.as_slice() {
			&[y1] => {
				let y0 = sum - y1;
				RoundCoeffs(vec![y0, y1 - y0])
			}
			&[y1, y_inf] => RoundEvals([y1, y_inf]).interpolate(sum),
			other => unreachable!("supported compositions have degree 1 or 2, got {}", other.len()),
		};
		transcript
			.message()
			.write_scalar_slice(coeffs.clone().truncate().coeffs());
		let r = binius_transcript::fiat_shamir::CanSample::sample(transcript);
		sum = coeffs.evaluate(&r);
		challenges.push(r);
	}

	let finals = read_folded(compute, cols, *challenges.last().expect("n_vars > 0"));
	(challenges, finals)
}

/// Folds `cols` by `r` and reads their (constant) values, in one `exec`.
pub(crate) fn read_folded<'s, F: BinaryField, C: Compute<F>>(
	compute: &'s C,
	cols: Vec<Column<C::FieldVec, C::FieldSlice<'s>>>,
	r: F,
) -> Vec<F> {
	let reads = cols
		.into_iter()
		.map(|col| {
			compute.then(compute.fold_highest_var(col, r), |folded| {
				compute.to_host(Column::Owned(folded))
			})
		})
		.collect();
	compute
		.exec(compute.join_all(reads))
		.into_iter()
		.map(|col| col[0])
		.collect()
}

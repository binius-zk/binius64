// Copyright 2026-2027 The Binius Developers

//! Sumcheck and MLE-check provers built on [`Compute`].
//!
//! Columns are stored as [`Column`]s on a backend and claims are evaluated together in a single
//! [`Compute::fold_pair_map_reduce`] pass over [`BoundComposition`]s.
//!
//! - [`ComputeMleCheckProver`]: implements [`MleCheckProver`] over any [`Compute`] backend,
//!   compatible with `binius-ip-prover` batching and decorators. Each round executes one
//!   [`Compute::fold_pair_map_reduce`] and one [`Compute::exec`]. [`MleCheckProver::fold`] only
//!   records the challenge; the next `execute` applies it inside the fused round op, and `finish`
//!   applies any pending final challenge via [`Compute::fold_highest_var`] before downloading via
//!   [`Compute::to_host`] (or downloads directly when `n_vars == 0`). Equality-indicator weighting
//!   is delegated to the backend via `eq_point`.
//! - [`prove`]: standalone plain sumcheck driver generic over [`Compute`], binding the highest
//!   variable first to match `binius_ip::sumcheck::verify`.

use std::iter;

use binius_compute::{BoundComposition, Column, Composition, Compute};
use binius_field::BinaryField;
use binius_ip::sumcheck::RoundCoeffs;
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};

use super::{common::MleCheckProver, round_evals::RoundEvals, round_state::RoundState};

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
	/// Creates a prover for `claims` at `point`.
	///
	/// # Preconditions
	///
	/// * `cols` must be non-empty.
	/// * Every column in `cols` must have `point.len()` variables (length `2^point.len()`).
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
		assert_eq!(self.n_vars, 0, "finish called before every variable was folded");
		read_evals(self.compute, self.cols, self.challenge)
	}

	fn eval_point(&self) -> &[F] {
		&self.point[..self.n_vars]
	}
}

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

	let finals = read_evals(compute, cols, Some(*challenges.last().expect("n_vars > 0")));
	(challenges, finals)
}

/// Folds `cols` by `r` (when `Some`) and reads their constant values, in one `exec`.
fn read_evals<'s, F: BinaryField, C: Compute<F>>(
	compute: &'s C,
	cols: Vec<Column<C::FieldVec, C::FieldSlice<'s>>>,
	r: Option<F>,
) -> Vec<F> {
	let reads = cols
		.into_iter()
		.map(|col| match r {
			Some(r) => compute.then(compute.fold_highest_var(col, r), |folded| {
				compute.to_host(Column::Owned(folded))
			}),
			None => compute.to_host(col),
		})
		.collect();
	compute
		.exec(compute.join_all(reads))
		.into_iter()
		.map(|col| {
			assert_eq!(col.len(), 1, "finished column must have length 1");
			col[0]
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use binius_alloc::GlobalAllocator;
	use binius_compute::{
		BoundComposition, Column, Composition, Compute, ReferenceCompute,
		fake::{ExecStats, FakeDeviceCompute},
	};
	use binius_field::{Ghash128b as F, arch::OptimalPackedB128 as P};
	use binius_ip::sumcheck::verify;
	use binius_math::{
		FieldBuffer,
		multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate},
		test_utils::random_scalars,
	};
	use binius_transcript::{ProverTranscript, fiat_shamir::HasherChallenger};
	use either::Either;
	use rand::{SeedableRng, rngs::StdRng};

	use super::{ComputeMleCheckProver, prove};
	use crate::sumcheck::{
		MleToSumCheckDecorator, PaddedSumcheckDecorator,
		batch::{batch_prove_and_write_evals, batch_prove_mle},
		common::MleCheckProver,
		mle_store::MleStore,
		multilinear_eval::MultilinearEvalEvaluator,
		prove_single_mlecheck,
		quadratic_mle_evaluator::QuadraticMleEvaluator,
		round_evaluator::{MleCheckRoundEvaluator, SharedMleCheckProver},
	};

	type Transcript = ProverTranscript<HasherChallenger<sha2::Sha256>>;
	/// Transcript bytes, final evals and challenges.
	type Out = (Vec<u8>, Vec<F>, Vec<F>);

	fn rng() -> StdRng {
		StdRng::seed_from_u64(0)
	}

	/// Uploads `cols` as owned columns.
	fn upload<'s, C: Compute<F>>(
		c: &C,
		cols: &[&Vec<F>],
	) -> Vec<Column<C::FieldVec, C::FieldSlice<'s>>> {
		cols.iter()
			.map(|col| Column::Owned(c.copy_field_from_host(col)))
			.collect()
	}

	/// Verifies the proof with the real verifier; returns the evaluation point (lowest variable
	/// first) and the verifier's reduced evaluation.
	fn verify_proof(
		mut transcript: Transcript,
		evals: &[F],
		challenges: &[F],
		degree: usize,
		claim: F,
	) -> (Vec<F>, F) {
		transcript.message().write_scalar_slice(evals);
		let mut verifier = transcript.into_verifier();
		let output = verify(challenges.len(), degree, claim, &mut verifier).unwrap();
		assert_eq!(output.challenges, challenges);
		let mut point = output.challenges;
		point.reverse();
		(point, output.eval)
	}

	fn bivariate_product<C: Compute<F>>(c: &C) {
		let n = 10;
		let mut rng = rng();
		let a = random_scalars::<F>(&mut rng, 1 << n);
		let b = random_scalars::<F>(&mut rng, 1 << n);
		let claim = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
		let cols = vec![c.copy_field_from_host(&a), c.copy_field_from_host(&b)];

		let mut transcript = Transcript::new(Default::default());
		let (challenges, evals) =
			prove(c, Composition::BivariateProduct, n, cols, claim, &mut transcript);
		let (point, eval) = verify_proof(transcript, &evals, &challenges, 2, claim);

		assert_eq!(eval, evals[0] * evals[1]);
		assert_eq!(evals[0], evaluate(&FieldBuffer::<F>::from_values(&a), &point));
		assert_eq!(evals[1], evaluate(&FieldBuffer::<F>::from_values(&b), &point));
	}

	/// Gruen-factored MLE-check of `sum_x eq(point, x) (a b - c)` with a random, unsatisfied `c`.
	fn gruen_mlecheck<C: Compute<F>>(c: &C) {
		let n = 10;
		let mut rng = rng();
		let point = random_scalars::<F>(&mut rng, n);
		let [a, b, cc] = [0, 1, 2].map(|_| random_scalars::<F>(&mut rng, 1 << n));
		let eq = eq_ind_partial_eval_scalars(&point);
		let claim: F = (0..1 << n).map(|i| eq[i] * (a[i] * b[i] - cc[i])).sum();
		let prover = ComputeMleCheckProver::new(
			c,
			upload(c, &[&a, &b, &cc]),
			vec![(claim, BoundComposition::mul_constraint([0, 1, 2]))],
			point.clone(),
		);

		let mut transcript = Transcript::new(Default::default());
		let output = prove_single_mlecheck(prover, &mut transcript);
		let (challenges, evals) = (output.challenges, output.multilinear_evals);
		transcript.message().write_scalar_slice(&evals);
		let mut verifier = transcript.into_verifier();
		let output = binius_ip::mlecheck::verify(&point, 2, claim, &mut verifier).unwrap();
		assert_eq!(output.challenges, challenges);
		let mut rho = challenges;
		rho.reverse();

		// The verifier's eval has the eq factor stripped.
		assert_eq!(output.eval, evals[0] * evals[1] - evals[2]);
		for (col, eval) in [&a, &b, &cc].into_iter().zip(&evals) {
			assert_eq!(*eval, evaluate(&FieldBuffer::<F>::from_values(col), &rho));
		}
	}

	#[test]
	fn sumcheck_reference() {
		bivariate_product(&ReferenceCompute);
		gruen_mlecheck(&ReferenceCompute);
	}

	/// Asserts one exec per round with no hidden syncs: `first` launches in the first round exec,
	/// `rest` in the others, and `last_launches` (one `fold_highest_var` per column) in the final
	/// fold-and-read exec.
	fn assert_rounds(per_exec: &[ExecStats], first: usize, rest: usize, last_launches: usize) {
		let (last, rounds) = per_exec.split_last().unwrap();
		assert!(per_exec.iter().all(|e| e.hidden_syncs == 0), "{per_exec:?}");
		assert_eq!(rounds[0].launches, first);
		assert!(rounds[1..].iter().all(|e| e.launches == rest), "{per_exec:?}");
		assert_eq!(last.launches, last_launches);
	}

	#[test]
	fn sumcheck_fake_device_counts() {
		let n = 10;
		let device = FakeDeviceCompute::<F>::default();
		bivariate_product(&device);
		let s = device.stats();
		// Two uploads of 2^n; each round and the final read is one exec; no bulk copies after
		// setup.
		assert_eq!((s.h2d_calls, s.h2d_elems), (2, 2 << n));
		assert_eq!(s.execs, n + 1);
		assert_eq!(s.launches, n + 2);
		assert_eq!((s.d2h_calls, s.d2h_elems), (n + 2, n * 2 + 2));
		assert_rounds(&s.per_exec, 1, 1, 2);

		let device = FakeDeviceCompute::<F>::default();
		gruen_mlecheck(&device);
		let s = device.stats();
		// Eq lives inside the op: one launch per round, like the plain sumcheck.
		assert_eq!(s.execs, n + 1);
		assert_eq!((s.h2d_calls, s.h2d_elems), (3, 3 << n));
		assert_eq!(s.d2h_elems, n * 2 + 3);
		assert_rounds(&s.per_exec, 1, 1, 3);
	}

	/// Three columns `a, b, c` over `n` variables, a point, and the honest claims: the eq-weighted
	/// sum of `a * b - c`, then of each column.
	struct Inst {
		n: usize,
		point: Vec<F>,
		cols: Vec<Vec<F>>,
		quad: F,
		evals: Vec<F>,
	}

	fn inst(n: usize, seed: u64) -> Inst {
		let mut rng = StdRng::seed_from_u64(seed);
		let point = random_scalars::<F>(&mut rng, n);
		let cols: Vec<Vec<F>> = (0..3).map(|_| random_scalars(&mut rng, 1 << n)).collect();
		let eq = eq_ind_partial_eval_scalars(&point);
		let weighted = |f: &dyn Fn(usize) -> F| (0..1 << n).map(|i| eq[i] * f(i)).sum();
		Inst {
			n,
			quad: weighted(&|i| cols[0][i] * cols[1][i] - cols[2][i]),
			evals: cols.iter().map(|c| weighted(&|i| c[i])).collect(),
			point,
			cols,
		}
	}

	/// One claim goes through `prove_single_mlecheck`, several through `batch_prove_mle`.
	fn run(prover: impl MleCheckProver<F>, single: bool) -> Out {
		let mut transcript = Transcript::new(Default::default());
		let (evals, challenges) = if single {
			let out = prove_single_mlecheck(prover, &mut transcript);
			(out.multilinear_evals, out.challenges)
		} else {
			let out = batch_prove_mle(vec![prover], &mut transcript);
			out.send_evals(&mut transcript);
			(out.multilinear_evals.concat(), out.challenges)
		};
		(transcript.finalize(), evals, challenges)
	}

	/// The real prover: the quadratic claim and, if `evals`, one `MultilinearEval` claim per
	/// column, all on one store. The last column is borrowed if `lent`.
	fn real<'a>(
		alloc: &'a GlobalAllocator,
		bufs: &'a [FieldBuffer<P>],
		i: &Inst,
		evals: bool,
		lent: bool,
	) -> impl MleCheckProver<F> + 'a {
		type Eval<'a> = Box<dyn MleCheckRoundEvaluator<F, P> + 'a>;
		let mut store = MleStore::new(i.n, alloc);
		let ids: Vec<_> = bufs
			.iter()
			.enumerate()
			.map(|(k, b)| {
				if lent && k == 2 {
					store.push(b.as_view())
				} else {
					store.push_owned(b.clone())
				}
			})
			.collect();
		let quad = QuadraticMleEvaluator::new(
			[ids[0], ids[1], ids[2]],
			|[a, b, c]: [P; 3]| a * b - c,
			|[a, b, _]: [P; 3]| a * b,
		);
		let mut claims: Vec<(F, Eval<'_>)> = vec![(i.quad, Box::new(quad))];
		if evals {
			let each =
				|(&id, &claim)| (claim, Box::new(MultilinearEvalEvaluator::new(id)) as Eval<'_>);
			claims.extend(ids.iter().zip(&i.evals).map(each));
		}
		SharedMleCheckProver::new(store, claims, i.point.clone())
	}

	fn real_evals<'a>(
		alloc: &'a GlobalAllocator,
		bufs: &'a [FieldBuffer<P>],
		i: &Inst,
	) -> impl MleCheckProver<F> + 'a {
		let mut store = MleStore::new(i.n, alloc);
		let claims: Vec<_> = (bufs.iter().zip(&i.evals))
			.map(|(b, &claim)| (claim, MultilinearEvalEvaluator::new(store.push_owned(b.clone()))))
			.collect();
		SharedMleCheckProver::new(store, claims, i.point.clone())
	}

	fn bufs(i: &Inst) -> Vec<FieldBuffer<P>> {
		i.cols.iter().map(|c| FieldBuffer::from_values(c)).collect()
	}

	/// The HAL prover of `real`; `lent` is the backend copy of the last column.
	fn hal<'a, C: Compute<F>>(
		c: &'a C,
		lent: Option<&'a C::FieldVec>,
		i: &Inst,
		evals: bool,
	) -> impl MleCheckProver<F> + 'a {
		let cols = i.cols.iter().enumerate().map(|(k, v)| match (k, lent) {
			(2, Some(l)) => Column::Borrowed(c.as_slice(l)),
			_ => Column::Owned(c.copy_field_from_host(v)),
		});
		let mut claims = vec![(i.quad, BoundComposition::mul_constraint([0, 1, 2]))];
		if evals {
			claims.extend(
				i.evals
					.iter()
					.enumerate()
					.map(|(k, &e)| (e, BoundComposition::identity(k))),
			);
		}
		ComputeMleCheckProver::new(c, cols.collect(), claims, i.point.clone())
	}

	fn hal_evals<'a, C: Compute<F>>(c: &'a C, i: &Inst) -> impl MleCheckProver<F> + 'a {
		let cols = i
			.cols
			.iter()
			.map(|v| Column::Owned(c.copy_field_from_host(v)));
		let claims = i
			.evals
			.iter()
			.enumerate()
			.map(|(k, &e)| (e, BoundComposition::identity(k)))
			.collect();
		ComputeMleCheckProver::new(c, cols.collect(), claims, i.point.clone())
	}

	/// Single-prover transcript-equality checks on one backend.
	fn check_single<C: Compute<F>>(c: &C) {
		let alloc = GlobalAllocator;
		// Includes n = 0, sizes below the packing width, and a single variable with a lent column.
		for (n, evals, lent) in [
			(0, false, false),
			(0, true, false),
			(0, true, true),
			(1, true, true),
			(2, false, false),
			(3, true, true),
			(8, false, false),
			(8, true, true),
			(10, false, false),
			(10, true, true),
			(10, true, false),
			(14, true, true),
			(14, false, false),
		] {
			let i = inst(n, n as u64);
			let b = bufs(&i);
			let dev = c.copy_field_from_host(&i.cols[2]);
			let want = run(real(&alloc, &b, &i, evals, lent), !evals);
			let got = run(hal(c, lent.then_some(&dev), &i, evals), !evals);
			assert_eq!(got, want, "n = {n}, evals = {evals}, lent = {lent}");
			// A lent column is read, never consumed or overwritten.
			assert_eq!(c.exec(c.to_host(Column::Borrowed(c.as_slice(&dev)))), i.cols[2]);
		}
	}

	#[test]
	fn single_reference() {
		check_single(&ReferenceCompute);
	}

	#[test]
	fn single_fake_device() {
		check_single(&FakeDeviceCompute::<F>::default());
	}

	/// The rerand shape through the decorators, `Either<quadratic, evals>`, the evals padded.
	fn batched(
		left: impl MleCheckProver<F>,
		right: impl MleCheckProver<F>,
		l: &Inst,
		r: &Inst,
	) -> Out {
		let provers = vec![
			PaddedSumcheckDecorator::new(
				MleToSumCheckDecorator::new(Either::Left(left)),
				0,
				vec![l.quad],
				3,
			),
			PaddedSumcheckDecorator::new(
				MleToSumCheckDecorator::new(Either::Right(right)),
				l.n - r.n,
				r.evals.clone(),
				3,
			),
		];
		let mut transcript = Transcript::new(Default::default());
		let out = batch_prove_and_write_evals(provers, &mut transcript);
		(transcript.finalize(), out.multilinear_evals.concat(), out.challenges)
	}

	fn check_batched<C: Compute<F>>(c: &C) {
		let alloc = GlobalAllocator;
		for (nl, nr) in [(9, 7), (5, 0), (0, 0)] {
			let (l, r) = (inst(nl, 1), inst(nr, 2));
			let (lb, rb) = (bufs(&l), bufs(&r));
			let want =
				batched(real(&alloc, &lb, &l, false, false), real_evals(&alloc, &rb, &r), &l, &r);
			assert_eq!(
				batched(hal(c, None, &l, false), hal_evals(c, &r), &l, &r),
				want,
				"hal + hal ({nl}, {nr})"
			);
			assert_eq!(
				batched(hal(c, None, &l, false), real_evals(&alloc, &rb, &r), &l, &r),
				want,
				"hal + real ({nl}, {nr})"
			);
			assert_eq!(
				batched(real(&alloc, &lb, &l, false, false), hal_evals(c, &r), &l, &r),
				want,
				"real + hal ({nl}, {nr})"
			);
		}
	}

	#[test]
	fn batched_reference() {
		check_batched(&ReferenceCompute);
	}

	#[test]
	fn batched_fake_device() {
		check_batched(&FakeDeviceCompute::<F>::default());
	}

	/// One exec per round plus the final read; nothing but the round's slots (and the one-element
	/// columns of `finish`) comes back; the backend never re-uploads.
	#[test]
	fn mlecheck_fake_device_counts() {
		let (n, slots, cols) = (10, 2 + 3, 3);
		let device = FakeDeviceCompute::<F>::default();
		let i = inst(n, 0);
		let lent = device.copy_field_from_host(&i.cols[2]);
		run(hal(&device, Some(&lent), &i, true), false);
		let s = device.stats();
		assert_eq!(s.execs, n + 1);
		assert_eq!(s.launches, n + cols);
		assert_eq!(s.hidden_syncs, 0);
		let (last, rounds) = s.per_exec.split_last().unwrap();
		assert!(
			rounds
				.iter()
				.all(|e| e.launches == 1 && e.hidden_syncs == 0),
			"{s:?}"
		);
		assert_eq!(last.launches, cols);
		assert_eq!(last.hidden_syncs, 0);
		// Uploads: the lent column and the two owned ones, once.
		assert_eq!(s.h2d_elems, 3 << n);
		assert_eq!(s.d2h_elems, n * slots + cols, "{s:?}");
	}

	/// Zero-variable prover: no rounds, no launches, one `exec` downloading the constant columns.
	#[test]
	fn mlecheck_zero_vars_fake_device_counts() {
		let cols = 3;
		let device = FakeDeviceCompute::<F>::default();
		let i = inst(0, 0);
		let lent = device.copy_field_from_host(&i.cols[2]);
		run(hal(&device, Some(&lent), &i, true), false);
		let s = device.stats();
		assert_eq!(s.execs, 1);
		assert_eq!(s.launches, 0);
		assert_eq!(s.hidden_syncs, 0);
		assert_eq!(s.h2d_elems, cols);
		assert_eq!(s.d2h_elems, cols);
		assert_eq!(
			s.per_exec,
			vec![ExecStats {
				launches: 0,
				hidden_syncs: 0
			}]
		);
	}
}

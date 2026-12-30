// Copyright 2026 The Binius Developers

mod mlecheck;

use binius_core::word::Word;
use binius_field::{Field, Ghash128b as B128, arch::OptimalPackedB128};
use binius_ip::sumcheck::verify;
use binius_math::{
	FieldBuffer,
	multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate},
	test_utils::random_scalars,
};
use binius_transcript::{ProverTranscript, fiat_shamir::HasherChallenger};
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::{
	BoundComposition, Column, Composition, Compute, ReferenceCompute, SimdCompute,
	fake::{ExecStats, FakeDeviceCompute},
	mlecheck::ComputeMleCheckProver,
	reference, sumcheck,
};

type Simd = SimdCompute<OptimalPackedB128>;

fn rng() -> StdRng {
	StdRng::seed_from_u64(0)
}

fn download<C: Compute<B128>>(c: &C, v: &C::FieldVec) -> Vec<B128> {
	c.exec(c.to_host(Column::Borrowed(c.as_slice(v))))
}

/// Uploads `cols` as owned columns.
fn upload<'s, C: Compute<B128>>(
	c: &C,
	cols: &[&Vec<B128>],
) -> Vec<Column<C::FieldVec, C::FieldSlice<'s>>> {
	cols.iter()
		.map(|col| Column::Owned(c.copy_field_from_host(col)))
		.collect()
}

fn random_words(rng: &mut StdRng, n: usize) -> Vec<Word> {
	(0..n).map(|_| Word::from_u64(rng.next_u64())).collect()
}

fn check_tensor_expand<C: Compute<B128>>(c: &C) {
	let point = random_scalars::<B128>(&mut rng(), 7);
	let got = download(c, &c.exec(c.tensor_expand(&point)));
	assert_eq!(got, eq_ind_partial_eval_scalars(&point));
}

fn check_inner_product_and_evaluate<C: Compute<B128>>(c: &C) {
	let mut rng = rng();
	// Include lengths below one packed element.
	for log_len in [0, 1, 2, 7] {
		let a = random_scalars::<B128>(&mut rng, 1 << log_len);
		let b = random_scalars::<B128>(&mut rng, 1 << log_len);
		let point = random_scalars::<B128>(&mut rng, log_len);
		let (a_dev, b_dev) = (c.copy_field_from_host(&a), c.copy_field_from_host(&b));
		let (a_s, b_s) = (c.as_slice(&a_dev), c.as_slice(&b_dev));
		let (ip, ev) =
			c.exec(c.join(c.inner_product(a_s, b_s), c.evaluate_multilinear(a_s, &point)));
		assert_eq!(ip, a.iter().zip(&b).map(|(&x, &y)| x * y).sum::<B128>());
		assert_eq!(ev, evaluate(&FieldBuffer::<B128>::from_values(&a), &point));
	}
}

fn check_fold_words<C: Compute<B128>>(c: &C) {
	let mut rng = rng();
	let weights: [B128; Word::BITS] = random_scalars::<B128>(&mut rng, Word::BITS)
		.try_into()
		.unwrap();
	for n_words in [1, 5, 64, 100] {
		let words = random_words(&mut rng, n_words);
		let dev = c.copy_words_from_host(&words);
		let got = download(c, &c.exec(c.fold_words(c.as_word_slice(&dev), &weights)));
		assert_eq!(got, reference::fold_words(&words, &weights));
	}
}

fn check_fold_highest_var<C: Compute<B128>>(c: &C) {
	let mut rng = rng();
	let r = random_scalars::<B128>(&mut rng, 1)[0];
	let cols: Vec<Vec<B128>> = (0..2).map(|_| random_scalars(&mut rng, 1 << 6)).collect();
	let owned = c.copy_field_from_host(&cols[0]);
	let lent = c.copy_field_from_host(&cols[1]);
	let folds = vec![
		c.fold_highest_var(Column::Owned(owned), r),
		c.fold_highest_var(Column::Borrowed(c.as_slice(&lent)), r),
	];
	let folded = c.exec(c.join_all(folds));
	for (col, dev) in cols.iter().zip(&folded) {
		let got = download(c, dev);
		let mut want = col.clone();
		reference::fold_highest_var(&mut want, r);
		assert_eq!(got, want);
	}
	// The borrowed input column must remain intact.
	assert_eq!(download(c, &lent), cols[1]);
}

/// `fold_pair_map_reduce` of `[a, b, c]` against a direct sum over the hypercube, for post-fold
/// sizes `n` in `log_ns`, with and without a fold and with and without eq.
fn check_fold_pair_map_reduce<C: Compute<B128>>(c: &C, log_ns: std::ops::RangeInclusive<usize>) {
	let mut rng = rng();
	let r = random_scalars::<B128>(&mut rng, 1)[0];
	let comps = [BoundComposition::mul_constraint([0, 1, 2])];
	for n in log_ns {
		for (fold, weighted) in [(false, false), (false, true), (true, false), (true, true)] {
			let len = 1 << (n + usize::from(fold));
			let [a, b, cc] = [0, 1, 2].map(|_| random_scalars::<B128>(&mut rng, len));
			let point = random_scalars::<B128>(&mut rng, n - 1);
			let mut dev = upload(c, &[&a, &b, &cc]);
			let got = c.exec(c.fold_pair_map_reduce(
				&mut dev,
				fold.then_some(r),
				weighted.then_some(point.as_slice()),
				&comps,
			));

			let folded = |col: &Vec<B128>| -> Vec<B128> {
				if !fold {
					return col.clone();
				}
				let mut out = col.clone();
				reference::fold_highest_var(&mut out, r);
				out
			};
			let [a, b, cc] = [a, b, cc].map(|col| folded(&col));
			let half = a.len() / 2;
			let eq = eq_ind_partial_eval_scalars(&point);
			let (mut y1, mut y_inf) = (B128::ZERO, B128::ZERO);
			for i in 0..half {
				let w = if weighted { eq[i] } else { B128::ONE };
				y1 += w * (a[i + half] * b[i + half] - cc[i + half]);
				y_inf += w * (a[i] + a[i + half]) * (b[i] + b[i + half]);
			}
			assert_eq!(got, vec![vec![y1, y_inf]], "n = {n}, fold = {fold}, weighted = {weighted}");
			if fold {
				let Column::Owned(v) = &dev[0] else {
					panic!("expected folded column to be owned");
				};
				assert_eq!(download(c, v), a);
			}
		}
	}
}

/// Multiple compositions (all four `Composition` variants) in one pass match the scalar reference,
/// both unweighted and eq-weighted.
fn check_multi_composition<C: Compute<B128>>(c: &C) {
	let mut rng = rng();
	let n = 8;
	let cols: Vec<Vec<B128>> = (0..4).map(|_| random_scalars(&mut rng, 1 << n)).collect();
	let point = random_scalars::<B128>(&mut rng, n - 1);
	let mut dev = upload(c, &cols.iter().collect::<Vec<_>>());
	let comps = [
		BoundComposition::mul_constraint([0, 1, 2]),
		BoundComposition::bivariate_product([2, 3]),
		BoundComposition::frac_add_numerator([0, 1, 2, 3]),
		BoundComposition::identity(0),
		BoundComposition::identity(3),
	];
	let views: Vec<&[B128]> = cols.iter().map(Vec::as_slice).collect();
	for eq in [None, Some(point.as_slice())] {
		let got = c.exec(c.fold_pair_map_reduce(&mut dev, None, eq, &comps));
		let want = reference::pair_map_reduce(&views, eq, &comps);
		assert_eq!(got, want);
	}
}

/// A column of the wrong length must panic, not be treated as broadcast.
fn wrong_length_column<C: Compute<B128>>(c: &C) {
	let mut cols = upload(c, &[&vec![B128::ONE; 8], &vec![B128::ONE; 2]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	c.exec(c.fold_pair_map_reduce(&mut cols, None, None, &comps));
}

/// Evaluates `comp` along a random line `lo + x * (lo + hi)` and verifies that `degree()` and
/// `eval_infinity()` match the line polynomial at a random challenge `x`.
fn check_degree(comp: Composition) {
	let mut rng = rng();
	let lo = random_scalars::<B128>(&mut rng, comp.n_in());
	let hi = random_scalars::<B128>(&mut rng, comp.n_in());
	let dir: Vec<B128> = (0..comp.n_in()).map(|i| lo[i] + hi[i]).collect();
	let y0 = comp.eval(&lo);
	let y1 = comp.eval(&hi);
	let y_inf = comp.eval_infinity(&dir);

	let x = random_scalars::<B128>(&mut rng, 1)[0];
	let at_x: Vec<B128> = (0..comp.n_in()).map(|i| lo[i] + x * dir[i]).collect();
	let got = comp.eval(&at_x);
	let expected = match comp.degree() {
		1 => y0 + (y1 - y0) * x,
		2 => {
			assert_ne!(y_inf, B128::ZERO, "degree is below 2");
			y0 + (y1 - y0 - y_inf) * x + y_inf * x * x
		}
		d => unreachable!("unexpected degree {d}"),
	};
	assert_eq!(got, expected);
}

#[test]
fn composition_degrees() {
	check_degree(Composition::Identity);
	check_degree(Composition::BivariateProduct);
	check_degree(Composition::MulConstraint);
	check_degree(Composition::FracAddNumerator);

	// Independent formula check for each variant (guards against shared bugs in
	// eval/eval_infinity).
	let x = random_scalars::<B128>(&mut rng(), 4);
	assert_eq!(Composition::Identity.eval(&x[..1]), x[0]);
	assert_eq!(Composition::BivariateProduct.eval(&x[..2]), x[0] * x[1]);
	assert_eq!(Composition::MulConstraint.eval(&x[..3]), x[0] * x[1] - x[2]);
	assert_eq!(Composition::FracAddNumerator.eval(&x), x[0] * x[3] + x[1] * x[2]);
}

fn run_ops<C: Compute<B128>>(c: &C) {
	check_tensor_expand(c);
	check_inner_product_and_evaluate(c);
	check_fold_words(c);
	check_fold_highest_var(c);
	check_fold_pair_map_reduce(c, 1..=6);
	check_multi_composition(c);
}

#[test]
fn ops_reference() {
	run_ops(&ReferenceCompute);
}

#[test]
fn ops_simd() {
	run_ops(&Simd::new());
}

#[test]
fn simd_log_width_boundary() {
	let width = OptimalPackedB128::LOG_WIDTH;
	check_fold_pair_map_reduce(&Simd::new(), 1..=width + 3);
	// Past the chunk size, so the eq suffix is folded by the reduce tree.
	check_fold_pair_map_reduce(&Simd::new(), 13..=15);
}

#[test]
#[should_panic(expected = "log_len")]
fn wrong_length_reference() {
	wrong_length_column(&ReferenceCompute);
}

#[test]
#[should_panic(expected = "log_len")]
fn wrong_length_simd() {
	wrong_length_column(&Simd::new());
}

#[test]
#[should_panic(expected = "log_len")]
fn wrong_length_fake_device() {
	wrong_length_column(&FakeDeviceCompute::<B128>::default());
}

#[test]
fn ops_fake_device() {
	run_ops(&FakeDeviceCompute::<B128>::default());
}

type Transcript = ProverTranscript<HasherChallenger<sha2::Sha256>>;

/// Verifies the proof with the real verifier; returns the evaluation point (lowest variable
/// first) and the verifier's reduced evaluation.
fn verify_proof(
	mut transcript: Transcript,
	evals: &[B128],
	challenges: &[B128],
	degree: usize,
	claim: B128,
) -> (Vec<B128>, B128) {
	transcript.message().write_scalar_slice(evals);
	let mut verifier = transcript.into_verifier();
	let output = verify(challenges.len(), degree, claim, &mut verifier).unwrap();
	assert_eq!(output.challenges, challenges);
	let mut point = output.challenges;
	point.reverse();
	(point, output.eval)
}

fn bivariate_product<C: Compute<B128>>(c: &C) {
	let n = 10;
	let mut rng = rng();
	let a = random_scalars::<B128>(&mut rng, 1 << n);
	let b = random_scalars::<B128>(&mut rng, 1 << n);
	let claim = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
	let cols = vec![c.copy_field_from_host(&a), c.copy_field_from_host(&b)];

	let mut transcript = Transcript::new(Default::default());
	let (challenges, evals) =
		sumcheck::prove(c, Composition::BivariateProduct, n, cols, claim, &mut transcript);
	let (point, eval) = verify_proof(transcript, &evals, &challenges, 2, claim);

	assert_eq!(eval, evals[0] * evals[1]);
	assert_eq!(evals[0], evaluate(&FieldBuffer::<B128>::from_values(&a), &point));
	assert_eq!(evals[1], evaluate(&FieldBuffer::<B128>::from_values(&b), &point));
}

/// Gruen-factored MLE-check of `sum_x eq(point, x) (a b - c)` with a random, unsatisfied `c`.
fn gruen_mlecheck<C: Compute<B128>>(c: &C) {
	let n = 10;
	let mut rng = rng();
	let point = random_scalars::<B128>(&mut rng, n);
	let [a, b, cc] = [0, 1, 2].map(|_| random_scalars::<B128>(&mut rng, 1 << n));
	let eq = eq_ind_partial_eval_scalars(&point);
	let claim: B128 = (0..1 << n).map(|i| eq[i] * (a[i] * b[i] - cc[i])).sum();
	let prover = ComputeMleCheckProver::new(
		c,
		upload(c, &[&a, &b, &cc]),
		vec![(claim, BoundComposition::mul_constraint([0, 1, 2]))],
		point.clone(),
	);

	let mut transcript = Transcript::new(Default::default());
	let output = binius_ip_prover::sumcheck::prove_single_mlecheck(prover, &mut transcript);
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
		assert_eq!(*eval, evaluate(&FieldBuffer::<B128>::from_values(col), &rho));
	}
}

#[test]
fn sumcheck_reference() {
	bivariate_product(&ReferenceCompute);
	gruen_mlecheck(&ReferenceCompute);
}

#[test]
fn sumcheck_simd() {
	bivariate_product(&Simd::new());
	gruen_mlecheck(&Simd::new());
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
	let device = FakeDeviceCompute::<B128>::default();
	bivariate_product(&device);
	let s = device.stats();
	// Two uploads of 2^n; each round and the final read is one exec; no bulk copies after setup.
	assert_eq!((s.h2d_calls, s.h2d_elems), (2, 2 << n));
	assert_eq!(s.execs, n + 1);
	assert_eq!(s.launches, n + 2);
	assert_eq!((s.d2h_calls, s.d2h_elems), (n + 2, n * 2 + 2));
	assert_rounds(&s.per_exec, 1, 1, 2);
	println!("bivariate product: {s:?}");

	let device = FakeDeviceCompute::<B128>::default();
	gruen_mlecheck(&device);
	let s = device.stats();
	// Eq lives inside the op: one launch per round, like the plain sumcheck.
	assert_eq!(s.execs, n + 1);
	assert_eq!((s.h2d_calls, s.h2d_elems), (3, 3 << n));
	assert_eq!(s.d2h_elems, n * 2 + 3);
	assert_rounds(&s.per_exec, 1, 1, 3);
	println!("gruen mlecheck: {s:?}");
}

#[test]
fn fake_device_empty_compositions_has_no_d2h_or_hidden_sync() {
	let mut rng = rng();
	let col = random_scalars::<B128>(&mut rng, 1 << 4);
	let r = random_scalars::<B128>(&mut rng, 1)[0];
	let device = FakeDeviceCompute::<B128>::default();
	let mut cols = upload(&device, &[&col]);
	let point = [r];
	let out = device.exec(device.then(
		device.fold_pair_map_reduce(&mut cols, Some(r), None, &[]),
		|evals| {
			assert!(evals.is_empty());
			device.tensor_expand(&point)
		},
	));
	let s = device.stats();
	assert_eq!(s.d2h_calls, 0);
	assert_eq!(s.d2h_elems, 0);
	assert_eq!(s.hidden_syncs, 0);
	assert_eq!(s.per_exec[0].hidden_syncs, 0);
	let mut want = col;
	reference::fold_highest_var(&mut want, r);
	let Column::Owned(folded) = &cols[0] else {
		panic!("expected owned column");
	};
	assert_eq!(download(&device, folded), want);
	assert_eq!(download(&device, &out), eq_ind_partial_eval_scalars(&[r]));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn out_of_bounds_column_index_panics() {
	let simd = Simd::new();
	let mut cols = upload(&simd, &[&vec![B128::ONE; 1 << 5]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	simd.exec(simd.fold_pair_map_reduce(&mut cols, None, None, &comps));
}

#[test]
#[should_panic(expected = "eq_point must have n - 1 coordinates")]
fn wrong_eq_point_len_fused_simd_panics() {
	let simd = Simd::new();
	let mut cols = upload(&simd, &[&vec![B128::ONE; 1 << 6], &vec![B128::ONE; 1 << 6]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	simd.exec(simd.fold_pair_map_reduce(
		&mut cols,
		Some(B128::ONE),
		Some(&[B128::ZERO; 2]),
		&comps,
	));
}

#[test]
fn fake_device_counts_hidden_sync() {
	let device = FakeDeviceCompute::<B128>::default();
	let col = device.copy_field_from_host(&[B128::ONE; 4]);
	let ip = device.inner_product(device.as_slice(&col), device.as_slice(&col));
	// The closure runs while the inner product's scalar is pending on the device.
	device.exec(device.then(ip, |_| device.to_host(Column::Borrowed(device.as_slice(&col)))));
	let s = device.stats();
	assert_eq!(s.hidden_syncs, 1);
	assert_eq!(
		s.per_exec[0],
		ExecStats {
			launches: 1,
			hidden_syncs: 1
		}
	);
}

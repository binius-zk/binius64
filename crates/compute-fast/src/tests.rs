// Copyright 2026-2027 The Binius Developers

use std::iter;

use binius_alloc::{Allocator, BufferPool, GlobalAllocator};
use binius_compute::{BoundComposition, Column, Composition, Compute, reference};
use binius_core::word::Word;
use binius_field::{Field, Ghash128b as B128, arch::OptimalPackedB128};
use binius_ip::sumcheck::verify;
use binius_ip_prover::sumcheck::{
	MleToSumCheckDecorator, PaddedSumcheckDecorator,
	batch::{batch_prove_and_write_evals, batch_prove_mle},
	common::MleCheckProver,
	compute::{self, ComputeMleCheckProver},
	mle_store::MleStore,
	multilinear_eval::MultilinearEvalEvaluator,
	prove_single_mlecheck,
	quadratic_mle_evaluator::QuadraticMleEvaluator,
	round_evaluator::{MleCheckRoundEvaluator, SharedMleCheckProver},
};
use binius_math::{
	FieldBuffer,
	multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate},
	test_utils::random_scalars,
};
use binius_transcript::{ProverTranscript, fiat_shamir::HasherChallenger};
use either::Either;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::FastCompute;

type P = OptimalPackedB128;
type Transcript = ProverTranscript<HasherChallenger<sha2::Sha256>>;
type Out = (Vec<u8>, Vec<B128>, Vec<B128>);

fn rng() -> StdRng {
	StdRng::seed_from_u64(0)
}

fn download<A: Allocator>(
	c: &FastCompute<P, A>,
	v: &<FastCompute<P, A> as Compute<B128>>::FieldVec,
) -> Vec<B128> {
	c.exec(c.to_host(Column::Borrowed(c.as_slice(v))))
}

type FastCol<'s, A> = Column<
	<FastCompute<P, A> as Compute<B128>>::FieldVec,
	<FastCompute<P, A> as Compute<B128>>::FieldSlice<'s>,
>;

fn upload<'s, A: Allocator>(c: &FastCompute<P, A>, cols: &[&Vec<B128>]) -> Vec<FastCol<'s, A>> {
	cols.iter()
		.map(|col| Column::Owned(c.copy_field_from_host(col)))
		.collect()
}

fn random_words(rng: &mut StdRng, n: usize) -> Vec<Word> {
	(0..n).map(|_| Word::from_u64(rng.next_u64())).collect()
}

fn check_fold_pair_map_reduce<A: Allocator>(
	c: &FastCompute<P, A>,
	log_ns: std::ops::RangeInclusive<usize>,
) {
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

fn run_ops_fast<A: Allocator>(c: &FastCompute<P, A>) {
	let mut rng = rng();

	// tensor_expand
	let point = random_scalars::<B128>(&mut rng, 7);
	let got = download(c, &c.exec(c.tensor_expand(&point)));
	assert_eq!(got, eq_ind_partial_eval_scalars(&point));

	// inner_product and evaluate_multilinear (including lengths below one packed element)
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

	// fold_words and fold_words_batch
	let weights: [B128; Word::BITS] = random_scalars::<B128>(&mut rng, Word::BITS)
		.try_into()
		.unwrap();
	let word_lists = [
		0,
		1,
		2,
		3,
		4,
		5,
		P::WIDTH - 1,
		P::WIDTH,
		P::WIDTH + 1,
		64,
		100,
	]
	.into_iter()
	.map(|n_words| random_words(&mut rng, n_words))
	.collect::<Vec<_>>();
	let devs = word_lists
		.iter()
		.map(|words| c.copy_words_from_host(words))
		.collect::<Vec<_>>();
	let slices = devs
		.iter()
		.map(|dev| c.as_word_slice(dev))
		.collect::<Vec<_>>();
	for (words, &slice) in iter::zip(&word_lists, &slices) {
		let got = download(c, &c.exec(c.fold_words(slice, &weights)));
		assert_eq!(got, reference::fold_words(words, &weights), "n_words = {}", words.len());
	}
	assert!(c.exec(c.fold_words_batch(&[], &weights)).is_empty());
	let batch = c.exec(c.fold_words_batch(&slices, &weights));
	assert_eq!(batch.len(), word_lists.len());
	for (words, folded) in iter::zip(&word_lists, &batch) {
		assert_eq!(
			download(c, folded),
			reference::fold_words(words, &weights),
			"batch n_words = {}",
			words.len()
		);
	}

	// fold_highest_var (owned and borrowed via join_all)
	let r = random_scalars::<B128>(&mut rng, 1)[0];
	let cols: Vec<Vec<B128>> = (0..2).map(|_| random_scalars(&mut rng, 1 << 6)).collect();
	let owned = c.copy_field_from_host(&cols[0]);
	let lent = c.copy_field_from_host(&cols[1]);
	let folded = c.exec(c.join_all(vec![
		c.fold_highest_var(Column::Owned(owned), r),
		c.fold_highest_var(Column::Borrowed(c.as_slice(&lent)), r),
	]));
	for (col, dev) in cols.iter().zip(&folded) {
		let mut want = col.clone();
		reference::fold_highest_var(&mut want, r);
		assert_eq!(download(c, dev), want);
	}
	assert_eq!(download(c, &lent), cols[1]);

	// fold_pair_map_reduce (single and multi-composition across all 4 Composition variants)
	check_fold_pair_map_reduce(c, 1..=6);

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
		assert_eq!(got, reference::pair_map_reduce(&views, eq, &comps));
	}
}

#[test]
fn ops_fast() {
	run_ops_fast(&FastCompute::<P>::new());
	let pool = BufferPool::new();
	run_ops_fast(&FastCompute::<P, _>::with_allocator(&pool));
}

fn run_log_width_boundary<A: Allocator>(c: &FastCompute<P, A>) {
	let width = P::LOG_WIDTH;
	check_fold_pair_map_reduce(c, 1..=width + 3);
	// Past the chunk size, so the eq suffix is folded by the reduce tree.
	check_fold_pair_map_reduce(c, 13..=15);
}

#[test]
fn fast_log_width_boundary() {
	run_log_width_boundary(&FastCompute::<P>::new());
	let pool = BufferPool::new();
	run_log_width_boundary(&FastCompute::<P, _>::with_allocator(&pool));
}

#[test]
fn to_host_parallel_matches_scalar_order() {
	// 2^17 B128 elements = 2 MiB (4 MiB read+write traffic), crossing the 1 MiB byte-budget floor
	// so the parallel unpack path is exercised for both owned and borrowed columns.
	let mut rng = rng();
	let values = random_scalars::<B128>(&mut rng, 1 << 17);
	let pool = BufferPool::new();
	let c = FastCompute::<P, _>::with_allocator(&pool);
	let buf = c.copy_field_from_host(&values);

	assert_eq!(c.exec(c.to_host(Column::Borrowed(c.as_slice(&buf)))), values);
	assert_eq!(c.exec(c.to_host(Column::Owned(buf))), values);
}

#[test]
#[should_panic(expected = "log_len")]
fn wrong_length_fast() {
	let c = FastCompute::<P>::new();
	let mut cols = upload(&c, &[&vec![B128::ONE; 8], &vec![B128::ONE; 2]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	c.exec(c.fold_pair_map_reduce(&mut cols, None, None, &comps));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn out_of_bounds_column_index_panics() {
	let c = FastCompute::<P>::new();
	let mut cols = upload(&c, &[&vec![B128::ONE; 1 << 5]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	c.exec(c.fold_pair_map_reduce(&mut cols, None, None, &comps));
}

#[test]
#[should_panic(expected = "eq_point must have n - 1 coordinates")]
fn wrong_eq_point_len_fused_panics() {
	let c = FastCompute::<P>::new();
	let mut cols = upload(&c, &[&vec![B128::ONE; 1 << 6], &vec![B128::ONE; 1 << 6]]);
	let comps = [BoundComposition::bivariate_product([0, 1])];
	c.exec(c.fold_pair_map_reduce(&mut cols, Some(B128::ONE), Some(&[B128::ZERO; 2]), &comps));
}

#[test]
#[should_panic(expected = "expects 2 columns, got 1")]
fn malformed_composition_arity_panics() {
	let c = FastCompute::<P>::new();
	let mut cols = upload(&c, &[&vec![B128::ONE; 1 << 5], &vec![B128::ONE; 1 << 5]]);
	let comps = [BoundComposition {
		composition: Composition::BivariateProduct,
		cols: vec![0],
	}];
	c.exec(c.fold_pair_map_reduce(&mut cols, None, None, &comps));
}

fn run_sumcheck_fast<A: Allocator>(c: &FastCompute<P, A>) {
	let n = 10;
	let mut rng = rng();

	// Plain bivariate product sumcheck
	let a = random_scalars::<B128>(&mut rng, 1 << n);
	let b = random_scalars::<B128>(&mut rng, 1 << n);
	let claim = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
	let cols = vec![c.copy_field_from_host(&a), c.copy_field_from_host(&b)];

	let mut transcript = Transcript::new(Default::default());
	let (challenges, evals) =
		compute::prove(c, Composition::BivariateProduct, n, cols, claim, &mut transcript);
	transcript.message().write_scalar_slice(&evals);
	let mut verifier = transcript.into_verifier();
	let output = verify(n, 2, claim, &mut verifier).unwrap();
	assert_eq!(output.challenges, challenges);
	let mut point = output.challenges;
	point.reverse();
	assert_eq!(output.eval, evals[0] * evals[1]);
	assert_eq!(evals[0], evaluate(&FieldBuffer::<B128>::from_values(&a), &point));
	assert_eq!(evals[1], evaluate(&FieldBuffer::<B128>::from_values(&b), &point));

	// Gruen MLE-check of a * b - c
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
	let output = prove_single_mlecheck(prover, &mut transcript);
	let (challenges, evals) = (output.challenges, output.multilinear_evals);
	transcript.message().write_scalar_slice(&evals);
	let mut verifier = transcript.into_verifier();
	let output = binius_ip::mlecheck::verify(&point, 2, claim, &mut verifier).unwrap();
	assert_eq!(output.challenges, challenges);
	let mut rho = challenges;
	rho.reverse();
	assert_eq!(output.eval, evals[0] * evals[1] - evals[2]);
	for (col, eval) in [&a, &b, &cc].into_iter().zip(&evals) {
		assert_eq!(*eval, evaluate(&FieldBuffer::<B128>::from_values(col), &rho));
	}
}

#[test]
fn sumcheck_fast() {
	run_sumcheck_fast(&FastCompute::<P>::new());
	let pool = BufferPool::new();
	run_sumcheck_fast(&FastCompute::<P, _>::with_allocator(&pool));
}

struct Inst {
	n: usize,
	point: Vec<B128>,
	cols: Vec<Vec<B128>>,
	quad: B128,
	evals: Vec<B128>,
}

fn inst(n: usize, seed: u64) -> Inst {
	let mut rng = StdRng::seed_from_u64(seed);
	let point = random_scalars::<B128>(&mut rng, n);
	let cols: Vec<Vec<B128>> = (0..3).map(|_| random_scalars(&mut rng, 1 << n)).collect();
	let eq = eq_ind_partial_eval_scalars(&point);
	let weighted = |f: &dyn Fn(usize) -> B128| (0..1 << n).map(|i| eq[i] * f(i)).sum();
	Inst {
		n,
		quad: weighted(&|i| cols[0][i] * cols[1][i] - cols[2][i]),
		evals: cols.iter().map(|c| weighted(&|i| c[i])).collect(),
		point,
		cols,
	}
}

fn run_mle(prover: impl MleCheckProver<B128>, single: bool) -> Out {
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

fn real<'a>(
	alloc: &'a GlobalAllocator,
	bufs: &'a [FieldBuffer<P>],
	i: &Inst,
	evals: bool,
	lent: bool,
) -> impl MleCheckProver<B128> + 'a {
	type Eval<'a> = Box<dyn MleCheckRoundEvaluator<B128, P> + 'a>;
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
	let mut claims: Vec<(B128, Eval<'_>)> = vec![(i.quad, Box::new(quad))];
	if evals {
		let each = |(&id, &claim)| (claim, Box::new(MultilinearEvalEvaluator::new(id)) as Eval<'_>);
		claims.extend(ids.iter().zip(&i.evals).map(each));
	}
	SharedMleCheckProver::new(store, claims, i.point.clone())
}

fn real_evals<'a>(
	alloc: &'a GlobalAllocator,
	bufs: &'a [FieldBuffer<P>],
	i: &Inst,
) -> impl MleCheckProver<B128> + 'a {
	let mut store = MleStore::new(i.n, alloc);
	let claims: Vec<_> = bufs
		.iter()
		.zip(&i.evals)
		.map(|(b, &claim)| (claim, MultilinearEvalEvaluator::new(store.push_owned(b.clone()))))
		.collect();
	SharedMleCheckProver::new(store, claims, i.point.clone())
}

fn bufs(i: &Inst) -> Vec<FieldBuffer<P>> {
	i.cols.iter().map(|c| FieldBuffer::from_values(c)).collect()
}

fn fast_prover<'a, A: Allocator>(
	c: &'a FastCompute<P, A>,
	lent: Option<&'a <FastCompute<P, A> as Compute<B128>>::FieldVec>,
	i: &Inst,
	evals: bool,
) -> impl MleCheckProver<B128> + 'a {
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

fn fast_evals<'a, A: Allocator>(
	c: &'a FastCompute<P, A>,
	i: &Inst,
) -> impl MleCheckProver<B128> + 'a {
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

fn run_mlecheck_single_matches_shared_prover<A: Allocator>(c: &FastCompute<P, A>) {
	let alloc = GlobalAllocator;
	for (n, evals, lent) in [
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
		let want = run_mle(real(&alloc, &b, &i, evals, lent), !evals);
		let got = run_mle(fast_prover(c, lent.then_some(&dev), &i, evals), !evals);
		assert_eq!(got, want, "n = {n}, evals = {evals}, lent = {lent}");
		assert_eq!(download(c, &dev), i.cols[2]);
	}
}

#[test]
fn mlecheck_single_matches_shared_prover() {
	run_mlecheck_single_matches_shared_prover(&FastCompute::<P>::new());
	let pool = BufferPool::new();
	run_mlecheck_single_matches_shared_prover(&FastCompute::<P, _>::with_allocator(&pool));
}

fn run_batched(
	left: impl MleCheckProver<B128>,
	right: impl MleCheckProver<B128>,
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

fn run_mlecheck_batched_matches_shared_prover<A: Allocator>(c: &FastCompute<P, A>) {
	let alloc = GlobalAllocator;
	let (l, r) = (inst(9, 1), inst(7, 2));
	let (lb, rb) = (bufs(&l), bufs(&r));
	let want =
		run_batched(real(&alloc, &lb, &l, false, false), real_evals(&alloc, &rb, &r), &l, &r);
	assert_eq!(run_batched(fast_prover(c, None, &l, false), fast_evals(c, &r), &l, &r), want);
	assert_eq!(
		run_batched(fast_prover(c, None, &l, false), real_evals(&alloc, &rb, &r), &l, &r),
		want
	);
	assert_eq!(run_batched(real(&alloc, &lb, &l, false, false), fast_evals(c, &r), &l, &r), want);
}

#[test]
fn mlecheck_batched_matches_shared_prover() {
	run_mlecheck_batched_matches_shared_prover(&FastCompute::<P>::new());
	let pool = BufferPool::new();
	run_mlecheck_batched_matches_shared_prover(&FastCompute::<P, _>::with_allocator(&pool));
}

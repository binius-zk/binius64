// Copyright 2026-2027 The Binius Developers

//! Gruen MLE-check of `a * b - c`: `SharedMleCheckProver` against `ComputeMleCheckProver`.

use binius_alloc::BufferPool;
use binius_compute::{BoundComposition, Column, Compute};
use binius_compute_fast::FastCompute;
use binius_field::{FieldOps, PackedField, arch::OptimalPackedB128};
use binius_ip_prover::sumcheck::{
	self, compute::ComputeMleCheckProver, mle_store::MleStore,
	quadratic_mle_evaluator::QuadraticMleEvaluator, round_evaluator::SharedMleCheckProver,
};
use binius_math::{
	FieldBuffer,
	multilinear::evaluate::evaluate_inplace,
	test_utils::{random_field_buffer, random_scalars},
};
use binius_transcript::{ProverTranscript, fiat_shamir::HasherChallenger};
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type P = OptimalPackedB128;
type F = <P as FieldOps>::Scalar;
type StdChallenger = HasherChallenger<sha2::Sha256>;

fn and_constraint<Pf: PackedField>([a, b, c]: [Pf; 3]) -> Pf {
	a * b - c
}

fn and_constraint_infinity<Pf: PackedField>([a, b, _c]: [Pf; 3]) -> Pf {
	a * b
}

fn bench_mlecheck(criterion: &mut Criterion) {
	let mut group = criterion.benchmark_group("mlecheck/and_constraint");
	let mut rng = StdRng::seed_from_u64(0);

	for n_vars in [16, 20, 22] {
		group.throughput(Throughput::Elements(1 << n_vars));
		let [a, b, c] = [0, 1, 2].map(|_| random_field_buffer::<P>(&mut rng, n_vars));
		let eval_point = random_scalars::<F>(&mut rng, n_vars);
		let composite = (0..1 << n_vars.saturating_sub(P::LOG_WIDTH))
			.map(|i| and_constraint([a.as_ref()[i], b.as_ref()[i], c.as_ref()[i]]))
			.collect::<Vec<_>>();
		let eval_claim = evaluate_inplace(FieldBuffer::new(n_vars, composite), &eval_point);
		let transcript = ProverTranscript::new(StdChallenger::default());

		let pool = BufferPool::new();
		let alloc = &pool;
		group.bench_function(format!("ip_prover/n_vars={n_vars}"), |bench| {
			bench.iter_batched(
				|| {
					(
						transcript.clone(),
						[&a, &b, &c].map(|col| FieldBuffer::from_view_in(&alloc, col.as_view())),
						eval_point.clone(),
					)
				},
				|(mut transcript, cols, eval_point)| {
					let mut store = MleStore::new(n_vars, &alloc);
					let cols = cols.map(|col| store.push_owned(col));
					let evaluator = QuadraticMleEvaluator::new(
						cols,
						and_constraint::<P>,
						and_constraint_infinity::<P>,
					);
					let prover =
						SharedMleCheckProver::new(store, [(eval_claim, evaluator)], eval_point);
					sumcheck::prove_single_mlecheck(prover, &mut transcript)
				},
				BatchSize::PerIteration,
			);
		});

		let compute = FastCompute::<P, _>::with_allocator(alloc);
		group.bench_function(format!("fast_compute/n_vars={n_vars}"), |bench| {
			bench.iter_batched(
				|| {
					(
						transcript.clone(),
						[&a, &b, &c]
							.map(|col| {
								compute
									.copy_field_from_host(&col.iter_scalars().collect::<Vec<_>>())
							})
							.into(),
					)
				},
				|(mut transcript, cols): (_, Vec<_>)| {
					let cols = cols.into_iter().map(Column::Owned).collect();
					let claims = vec![(eval_claim, BoundComposition::mul_constraint([0, 1, 2]))];
					let prover =
						ComputeMleCheckProver::new(&compute, cols, claims, eval_point.clone());
					sumcheck::prove_single_mlecheck(prover, &mut transcript)
				},
				BatchSize::PerIteration,
			);
		});
	}

	group.finish();
}

criterion_group!(mlecheck, bench_mlecheck);
criterion_main!(mlecheck);

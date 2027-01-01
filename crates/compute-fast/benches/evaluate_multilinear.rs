// Copyright 2026-2027 The Binius Developers

//! Benchmarks [`FastCompute::evaluate_multilinear`], mirroring `binius-math`'s
//! `multilinear_evaluate`.

use std::hint::black_box;

use binius_compute::Compute;
use binius_compute_fast::FastCompute;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_evaluate_multilinear(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/evaluate_multilinear");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);

	for n_vars in [16, 20, 22] {
		let data_size = (1 << (n_vars - P::LOG_WIDTH)) * size_of::<P>();
		group.throughput(Throughput::Bytes(data_size as u64));

		let mle = compute.copy_field_from_host(&random_scalars::<F>(&mut rng, 1 << n_vars));
		let point = random_scalars::<F>(&mut rng, n_vars);
		let mle_s = compute.as_slice(&mle);
		group.bench_function(BenchmarkId::new("n_vars", n_vars), |b| {
			b.iter(|| {
				compute.exec(compute.evaluate_multilinear(black_box(mle_s), black_box(&point)))
			});
		});
	}

	group.finish();
}

criterion_group!(benches, bench_evaluate_multilinear);
criterion_main!(benches);

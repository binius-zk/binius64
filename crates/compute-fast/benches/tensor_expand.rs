// Copyright 2026-2027 The Binius Developers

//! Benchmarks [`FastCompute::tensor_expand`], mirroring `binius-math`'s `eq_ind_partial_eval`.

use std::hint::black_box;

use binius_compute::Compute;
use binius_compute_fast::FastCompute;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_tensor_expand(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/tensor_expand");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);

	// Straddles L2/L3 cache sizes where parallel expansion strategies transition.
	for n_vars in [16, 18, 20, 22, 24] {
		group.throughput(Throughput::Elements(1u64 << n_vars));
		let point = random_scalars::<F>(&mut rng, n_vars);
		group.bench_function(BenchmarkId::new("n_vars", n_vars), |b| {
			b.iter(|| compute.exec(compute.tensor_expand(black_box(&point))));
		});
	}

	group.finish();
}

criterion_group!(benches, bench_tensor_expand);
criterion_main!(benches);

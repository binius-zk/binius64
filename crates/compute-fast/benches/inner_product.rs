// Copyright 2026-2027 The Binius Developers

//! Benchmarks [`FastCompute::inner_product`].

use std::hint::black_box;

use binius_compute::Compute;
use binius_compute_fast::FastCompute;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_inner_product(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/inner_product");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);

	for n_vars in [16, 20, 22] {
		let bytes = 2 * (1 << (n_vars - P::LOG_WIDTH)) * size_of::<P>();
		group.throughput(Throughput::Bytes(bytes as u64));

		let a = compute.copy_field_from_host(&random_scalars::<F>(&mut rng, 1 << n_vars));
		let b = compute.copy_field_from_host(&random_scalars::<F>(&mut rng, 1 << n_vars));
		let (a_s, b_s) = (compute.as_slice(&a), compute.as_slice(&b));
		group.bench_function(BenchmarkId::new("n_vars", n_vars), |bench| {
			bench.iter(|| compute.exec(compute.inner_product(black_box(a_s), black_box(b_s))));
		});
	}

	group.finish();
}

criterion_group!(benches, bench_inner_product);
criterion_main!(benches);

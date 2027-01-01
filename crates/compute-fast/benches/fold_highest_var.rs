// Copyright 2026-2027 The Binius Developers

//! Benchmarks [`FastCompute::fold_highest_var`] on both owned (in-place) and borrowed
//! (out-of-place) columns.

use std::hint::black_box;

use binius_compute::{Column, Compute};
use binius_compute_fast::FastCompute;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_fold_highest_var(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/fold_highest_var");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);
	let challenge = random_scalars::<F>(&mut rng, 1)[0];

	for n_vars in [16, 20, 22] {
		group.throughput(Throughput::Elements(1u64 << n_vars));
		let buf = compute.copy_field_from_host(&random_scalars::<F>(&mut rng, 1 << n_vars));

		group.bench_function(BenchmarkId::new("owned", format!("n_vars={n_vars}")), |b| {
			b.iter_batched(
				|| buf.clone(),
				|col| {
					compute.exec(compute.fold_highest_var(Column::Owned(col), black_box(challenge)))
				},
				BatchSize::LargeInput,
			);
		});

		let slice = compute.as_slice(&buf);
		group.bench_function(BenchmarkId::new("borrowed", format!("n_vars={n_vars}")), |b| {
			b.iter_batched(
				|| slice,
				|s| {
					compute.exec(
						compute
							.fold_highest_var(Column::Borrowed(black_box(s)), black_box(challenge)),
					)
				},
				BatchSize::LargeInput,
			);
		});
	}

	group.finish();
}

criterion_group!(benches, bench_fold_highest_var);
criterion_main!(benches);

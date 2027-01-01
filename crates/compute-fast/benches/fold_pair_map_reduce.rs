// Copyright 2026-2027 The Binius Developers

//! Benchmarks individual [`FastCompute::fold_pair_map_reduce`] rounds across compositions,
//! unweighted vs eq-weighted paths, and fused owned/borrowed folds.

use std::hint::black_box;

use binius_compute::{BoundComposition, Column, Compute};
use binius_compute_fast::FastCompute;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_fold_pair_map_reduce(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/fold_pair_map_reduce");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);
	let challenge = random_scalars::<F>(&mut rng, 1)[0];

	let identity = [BoundComposition::identity(0)];
	let bivar = [BoundComposition::bivariate_product([0, 1])];
	let mul = [BoundComposition::mul_constraint([0, 1, 2])];
	let frac_add = [BoundComposition::frac_add_numerator([0, 1, 2, 3])];

	for n_vars in [16, 20, 22] {
		group.throughput(Throughput::Elements(1u64 << n_vars));
		let bufs: Vec<_> = (0..4)
			.map(|_| compute.copy_field_from_host(&random_scalars::<F>(&mut rng, 1 << n_vars)))
			.collect();
		let eq_unfused = random_scalars::<F>(&mut rng, n_vars - 1);
		let eq_fused = random_scalars::<F>(&mut rng, n_vars - 2);

		// Unweighted map-reduce (no fold)
		let mut bivar_cols = vec![
			Column::Borrowed(compute.as_slice(&bufs[0])),
			Column::Borrowed(compute.as_slice(&bufs[1])),
		];
		group.bench_function(
			BenchmarkId::new("unweighted/bivariate_product", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| {
					compute.exec(compute.fold_pair_map_reduce(
						&mut bivar_cols,
						None,
						None,
						black_box(&bivar),
					))
				});
			},
		);

		// Eq-weighted map-reduce (no fold) for each composition family
		let mut id_cols = vec![Column::Borrowed(compute.as_slice(&bufs[0]))];
		group.bench_function(
			BenchmarkId::new("eq_weighted/identity", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| {
					compute.exec(compute.fold_pair_map_reduce(
						&mut id_cols,
						None,
						Some(black_box(&eq_unfused)),
						black_box(&identity),
					))
				});
			},
		);

		let mut mul_cols = vec![
			Column::Borrowed(compute.as_slice(&bufs[0])),
			Column::Borrowed(compute.as_slice(&bufs[1])),
			Column::Borrowed(compute.as_slice(&bufs[2])),
		];
		group.bench_function(
			BenchmarkId::new("eq_weighted/mul_constraint", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| {
					compute.exec(compute.fold_pair_map_reduce(
						&mut mul_cols,
						None,
						Some(black_box(&eq_unfused)),
						black_box(&mul),
					))
				});
			},
		);

		let mut frac_cols = vec![
			Column::Borrowed(compute.as_slice(&bufs[0])),
			Column::Borrowed(compute.as_slice(&bufs[1])),
			Column::Borrowed(compute.as_slice(&bufs[2])),
			Column::Borrowed(compute.as_slice(&bufs[3])),
		];
		group.bench_function(
			BenchmarkId::new("eq_weighted/frac_add_numerator", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| {
					compute.exec(compute.fold_pair_map_reduce(
						&mut frac_cols,
						None,
						Some(black_box(&eq_unfused)),
						black_box(&frac_add),
					))
				});
			},
		);

		// Eq-weighted fused fold + map-reduce on owned columns (in-place fold)
		group.bench_function(
			BenchmarkId::new("fused_owned/mul_constraint", format!("n_vars={n_vars}")),
			|b| {
				b.iter_batched_ref(
					|| {
						bufs[..3]
							.iter()
							.map(|buf| Column::Owned(buf.clone()))
							.collect::<Vec<_>>()
					},
					|cols| {
						compute.exec(compute.fold_pair_map_reduce(
							cols,
							Some(black_box(challenge)),
							Some(black_box(&eq_fused)),
							black_box(&mul),
						))
					},
					BatchSize::LargeInput,
				);
			},
		);

		// Eq-weighted fused fold + map-reduce on borrowed columns (out-of-place first fold)
		group.bench_function(
			BenchmarkId::new("fused_borrowed/mul_constraint", format!("n_vars={n_vars}")),
			|b| {
				b.iter_batched_ref(
					|| {
						bufs[..3]
							.iter()
							.map(|buf| Column::Borrowed(compute.as_slice(buf)))
							.collect::<Vec<_>>()
					},
					|cols| {
						compute.exec(compute.fold_pair_map_reduce(
							cols,
							Some(black_box(challenge)),
							Some(black_box(&eq_fused)),
							black_box(&mul),
						))
					},
					BatchSize::LargeInput,
				);
			},
		);
	}

	group.finish();
}

criterion_group!(benches, bench_fold_pair_map_reduce);
criterion_main!(benches);

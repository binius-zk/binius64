// Copyright 2025 Irreducible Inc.
// Copyright 2026-2027 The Binius Developers

use binius_alloc::GlobalAllocator;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::{
	multilinear::{
		eq_prefix::eq_ind_prefix_partial_eval_in,
		hypercube::{Hypercube, InfCube, OneCube, eq_ind_partial_eval},
	},
	test_utils::random_scalars,
};
use criterion::{
	BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
	measurement::WallTime,
};
use rand::{SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_cube<Cube: Hypercube>(group: &mut BenchmarkGroup<'_, WallTime>, cube: &str, point: &[F]) {
	// One instantiation per basis, since the basis is a type parameter.
	let id = BenchmarkId::new(cube, format!("n_vars={}", point.len()));
	group.bench_function(id, |b| {
		b.iter(|| eq_ind_partial_eval::<Cube, P>(point));
	});
}

fn bench_eq_ind_partial_eval(c: &mut Criterion) {
	let mut group = c.benchmark_group("eq_ind_partial_eval");

	let mut rng = StdRng::seed_from_u64(0);

	// The sizes straddle the point where the expansion stops fitting in cache, which is where the
	// two build strategies swap places.
	for n_vars in [16, 18, 20, 22, 24] {
		// Throughput is measured in the number of output elements, which is the size of the
		// returned tensor over the n-dimensional hypercube.
		let n_output_elems = 1u64 << n_vars;
		group.throughput(Throughput::Elements(n_output_elems));

		let point = random_scalars::<F>(&mut rng, n_vars);
		bench_cube::<OneCube>(&mut group, "one_cube", &point);
		bench_cube::<InfCube>(&mut group, "inf_cube", &point);

		// A prefix filling three quarters of the buffer.
		let m = 3 << (n_vars - 2);
		let id = BenchmarkId::new("one_cube_prefix_3/4", format!("n_vars={n_vars}"));
		group.bench_function(id, |b| {
			b.iter(|| eq_ind_prefix_partial_eval_in::<_, P>(&GlobalAllocator, m, &point));
		});
	}

	group.finish();
}

criterion_group!(benches, bench_eq_ind_partial_eval);
criterion_main!(benches);

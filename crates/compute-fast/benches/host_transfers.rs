// Copyright 2026 The Binius Developers

//! Benchmarks host transfer operations on [`FastCompute`]: `copy_field_from_host`,
//! `copy_words_from_host`, and `to_host` (owned and borrowed).

use std::hint::black_box;

use binius_compute::{Column, Compute};
use binius_compute_fast::FastCompute;
use binius_core::word::Word;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{Rng, SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_host_transfers(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/host_transfers");
	let compute = FastCompute::<P>::new();
	let mut rng = StdRng::seed_from_u64(0);

	for n_vars in [16, 20, 22] {
		let len = 1usize << n_vars;
		group.throughput(Throughput::Elements(len as u64));

		let values = random_scalars::<F>(&mut rng, len);
		let words: Vec<Word> = (0..len).map(|_| Word::from_u64(rng.next_u64())).collect();
		let buf = compute.copy_field_from_host(&values);

		group.bench_function(
			BenchmarkId::new("copy_field_from_host", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| compute.copy_field_from_host(black_box(&values)));
			},
		);

		group.bench_function(
			BenchmarkId::new("copy_words_from_host", format!("n_vars={n_vars}")),
			|b| {
				b.iter(|| compute.copy_words_from_host(black_box(&words)));
			},
		);

		let slice = compute.as_slice(&buf);
		group.bench_function(
			BenchmarkId::new("to_host/borrowed", format!("n_vars={n_vars}")),
			|b| {
				b.iter_batched(
					|| slice,
					|s| compute.exec(compute.to_host(Column::Borrowed(black_box(s)))),
					BatchSize::LargeInput,
				);
			},
		);

		group.bench_function(BenchmarkId::new("to_host/owned", format!("n_vars={n_vars}")), |b| {
			b.iter_batched(
				|| buf.clone(),
				|owned| compute.exec(compute.to_host(Column::Owned(owned))),
				BatchSize::LargeInput,
			);
		});
	}

	group.finish();
}

criterion_group!(benches, bench_host_transfers);
criterion_main!(benches);

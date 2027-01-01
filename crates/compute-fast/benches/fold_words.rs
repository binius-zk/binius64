// Copyright 2026-2027 The Binius Developers

//! Benchmarks [`FastCompute::fold_words`].

use std::hint::black_box;

use binius_alloc::BufferPool;
use binius_compute::Compute;
use binius_compute_fast::FastCompute;
use binius_core::word::Word;
use binius_field::arch::{OptimalB128, OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::{Rng, SeedableRng, rngs::StdRng};

type F = OptimalB128;
type P = OptimalPackedB128;

fn bench_fold_words(c: &mut Criterion) {
	let mut group = c.benchmark_group("fast_compute/fold_words");
	let pool = BufferPool::new();
	let compute = FastCompute::<P, _>::with_allocator(&pool);
	let mut rng = StdRng::seed_from_u64(0);
	let weights: [F; Word::BITS] = random_scalars::<F>(&mut rng, Word::BITS)
		.try_into()
		.expect("weights length equals Word::BITS");

	// Sizes straddle the BitAxisFolder parallel task floor (2^12 words).
	for log_n_words in [10, 12, 14, 16, 20] {
		let n_words = 1usize << log_n_words;
		group.throughput(Throughput::Elements(n_words as u64));

		let words: Vec<Word> = (0..n_words)
			.map(|_| Word::from_u64(rng.next_u64()))
			.collect();
		let words_dev = compute.copy_words_from_host(&words);
		let words_s = compute.as_word_slice(&words_dev);
		group.bench_with_input(BenchmarkId::from_parameter(n_words), &n_words, |b, _| {
			b.iter(|| compute.exec(compute.fold_words(black_box(words_s), black_box(&weights))));
		});
	}

	group.finish();
}

criterion_group!(benches, bench_fold_words);
criterion_main!(benches);

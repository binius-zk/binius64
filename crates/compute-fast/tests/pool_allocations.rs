// Copyright 2026-2027 The Binius Developers

//! That a pooled [`FastCompute`] stops going to the global allocator for its large buffers.
//!
//! This is an integration test rather than a unit test because it installs a
//! `#[global_allocator]`, which is a whole-binary choice.

use std::{
	alloc::{GlobalAlloc, Layout, System},
	sync::{
		Mutex,
		atomic::{AtomicBool, AtomicUsize, Ordering},
	},
};

use binius_alloc::{Allocator, BufferPool};
use binius_compute::{BoundComposition, Column, Compute};
use binius_compute_fast::FastCompute;
use binius_core::word::Word;
use binius_field::{Ghash128b as B128, arch::OptimalPackedB128};
use binius_math::test_utils::random_scalars;
use rand::{Rng, SeedableRng, rngs::StdRng};

/// Allocations at or above this size are counted in the main large-buffer test.
const LARGE: usize = 256 * 1024;

static THRESHOLD: AtomicUsize = AtomicUsize::new(LARGE);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static COUNTING: AtomicBool = AtomicBool::new(false);

/// Counts allocations at or above `THRESHOLD` while armed, forwarding all calls to `System`.
struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		if COUNTING.load(Ordering::Relaxed) && layout.size() >= THRESHOLD.load(Ordering::Relaxed) {
			ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
		}
		unsafe { System.alloc(layout) }
	}

	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		unsafe { System.dealloc(ptr, layout) }
	}
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Serializes tests in this binary since the allocation counter is process-global.
static MEASURING: Mutex<()> = Mutex::new(());

fn count_allocs(threshold: usize, f: impl FnOnce()) -> usize {
	THRESHOLD.store(threshold, Ordering::Relaxed);
	ALLOC_COUNT.store(0, Ordering::Relaxed);
	COUNTING.store(true, Ordering::Relaxed);
	f();
	COUNTING.store(false, Ordering::Relaxed);
	ALLOC_COUNT.load(Ordering::Relaxed)
}

type P = OptimalPackedB128;

const LOG_LEN: usize = 16;
const ITERS: usize = 4;

struct Inputs<'a> {
	scalars: &'a [B128],
	words: &'a [Word],
	weights: &'a [B128; Word::BITS],
	point: &'a [B128],
	comps: &'a [BoundComposition],
}

fn run_ops<A: Allocator>(
	c: &FastCompute<P, A>,
	inputs: &Inputs<'_>,
	borrowed: [&<FastCompute<P, A> as Compute<B128>>::FieldVec; 3],
) {
	// copy_field_from_host (1 MiB)
	drop(c.copy_field_from_host(inputs.scalars));

	// copy_words_from_host (512 KiB)
	drop(c.copy_words_from_host(inputs.words));

	// tensor_expand (1 MiB)
	drop(c.exec(c.tensor_expand(inputs.point)));

	// evaluate_multilinear
	let _ = c.exec(c.evaluate_multilinear(c.as_slice(borrowed[0]), inputs.point));

	// fold_words and fold_words_batch (512 KiB output per slice)
	drop(c.exec(c.fold_words(inputs.words, inputs.weights)));
	drop(c.exec(c.fold_words_batch(&[inputs.words, inputs.words], inputs.weights)));

	// fold_highest_var on borrowed slice (512 KiB output)
	drop(c.exec(c.fold_highest_var(Column::Borrowed(c.as_slice(borrowed[0])), inputs.point[0])));

	// fold_pair_map_reduce (fused borrowed, three 512 KiB folded outputs)
	let mut cols: Vec<_> = borrowed
		.iter()
		.map(|b| Column::Borrowed(c.as_slice(b)))
		.collect();
	let _ = c.exec(c.fold_pair_map_reduce(
		&mut cols,
		Some(inputs.point[0]),
		Some(&inputs.point[..LOG_LEN - 2]),
		inputs.comps,
	));
}

#[test]
fn a_pooled_fast_compute_stops_allocating_large_buffers_globally() {
	let _measuring = MEASURING
		.lock()
		.expect("no test in this binary panics while holding this");
	let mut rng = StdRng::seed_from_u64(0);

	let scalars = random_scalars::<B128>(&mut rng, 1 << LOG_LEN);
	let words: Vec<Word> = (0..1 << LOG_LEN)
		.map(|_| Word::from_u64(rng.next_u64()))
		.collect();
	let weights: [B128; Word::BITS] = random_scalars::<B128>(&mut rng, Word::BITS)
		.try_into()
		.unwrap();
	let point = random_scalars::<B128>(&mut rng, LOG_LEN);
	let comps = [BoundComposition::mul_constraint([0, 1, 2])];
	let inputs = Inputs {
		scalars: &scalars,
		words: &words,
		weights: &weights,
		point: &point,
		comps: &comps,
	};

	let global = FastCompute::<P>::new();
	let pool = BufferPool::new();
	let pooled = FastCompute::<P, _>::with_allocator(&pool);

	let g_a = global.copy_field_from_host(&scalars);
	let g_b = global.copy_field_from_host(&scalars);
	let g_c = global.copy_field_from_host(&scalars);
	let p_a = pooled.copy_field_from_host(&scalars);
	let p_b = pooled.copy_field_from_host(&scalars);
	let p_c = pooled.copy_field_from_host(&scalars);

	// Warm both backends first so neither count includes one-off Rayon setup.
	run_ops(&global, &inputs, [&g_a, &g_b, &g_c]);
	run_ops(&pooled, &inputs, [&p_a, &p_b, &p_c]);

	let global_allocs = count_allocs(LARGE, || {
		for _ in 0..ITERS {
			run_ops(&global, &inputs, [&g_a, &g_b, &g_c]);
		}
	});
	let pooled_allocs = count_allocs(LARGE, || {
		for _ in 0..ITERS {
			run_ops(&pooled, &inputs, [&p_a, &p_b, &p_c]);
		}
	});

	// Each iteration executes multiple >= 256 KiB allocations in the global backend.
	assert!(
		global_allocs >= ITERS * 6,
		"expected at least {} large allocations, got {global_allocs}",
		ITERS * 6
	);
	assert_eq!(
		pooled_allocs, 0,
		"pooled FastCompute must stop allocating >= {LARGE}B globally after warmup (got {pooled_allocs})"
	);
}

#[test]
fn a_pooled_evaluate_multilinear_stops_allocating_scratch_globally() {
	let _measuring = MEASURING
		.lock()
		.expect("no test in this binary panics while holding this");
	let mut rng = StdRng::seed_from_u64(1);

	// 18 variables => split at 9 => 2^9 * 16B = 8 KiB per scratch buffer (eq_tensor, scalars,
	// residual FieldBuffer).
	const EVAL_VARS: usize = 18;
	const SCRATCH_THRESHOLD: usize = 8 * 1024;

	let scalars = random_scalars::<B128>(&mut rng, 1 << EVAL_VARS);
	let point = random_scalars::<B128>(&mut rng, EVAL_VARS);

	let global = FastCompute::<P>::new();
	let pool = BufferPool::new();
	let pooled = FastCompute::<P, _>::with_allocator(&pool);

	let g_mle = global.copy_field_from_host(&scalars);
	let p_mle = pooled.copy_field_from_host(&scalars);

	let _ = global.exec(global.evaluate_multilinear(global.as_slice(&g_mle), &point));
	let _ = pooled.exec(pooled.evaluate_multilinear(pooled.as_slice(&p_mle), &point));

	let global_allocs = count_allocs(SCRATCH_THRESHOLD, || {
		for _ in 0..ITERS {
			let _ = global.exec(global.evaluate_multilinear(global.as_slice(&g_mle), &point));
		}
	});
	let pooled_allocs = count_allocs(SCRATCH_THRESHOLD, || {
		for _ in 0..ITERS {
			let _ = pooled.exec(pooled.evaluate_multilinear(pooled.as_slice(&p_mle), &point));
		}
	});

	assert!(
		global_allocs >= ITERS * 2,
		"expected at least {} scratch allocations, got {global_allocs}",
		ITERS * 2
	);
	assert_eq!(
		pooled_allocs, 0,
		"pooled evaluate_multilinear must recycle scratch buffers after warmup (got {pooled_allocs})"
	);
}

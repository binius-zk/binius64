// Copyright 2026-2027 The Binius Developers
// Copyright 2025 Irreducible Inc.
//! SHA-512 hash benchmark

mod utils;

use std::alloc::System;

use binius_examples::circuits::{
	sha512::Sha512Example,
	utils::{HasherInstance, HasherParams},
};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use peakmem_alloc::PeakMemAlloc;
use utils::{ExampleBenchmark, HashBenchConfig, print_benchmark_header, run_cs_benchmark};

// Global allocator that tracks peak memory usage
#[global_allocator]
static SHA512_PEAK_ALLOC: PeakMemAlloc<System> = PeakMemAlloc::new(System);

struct Sha512Benchmark {
	config: HashBenchConfig,
}

impl Sha512Benchmark {
	fn new() -> Self {
		let config = HashBenchConfig::from_env();
		Self { config }
	}
}

impl ExampleBenchmark for Sha512Benchmark {
	type Params = HasherParams;
	type Instance = HasherInstance;
	type Example = Sha512Example;

	fn create_params(&self) -> Self::Params {
		HasherParams {
			message_len: Some(self.config.max_bytes),
			max_message_len: None,
		}
	}

	fn create_instance(&self) -> Self::Instance {
		HasherInstance {
			random_message: false,
			random_message_len: None,
			message: None,
		}
	}

	fn bench_name(&self) -> String {
		format!("message_bytes_{}", self.config.max_bytes)
	}

	fn throughput(&self) -> Throughput {
		Throughput::Bytes(self.config.max_bytes as u64)
	}

	fn proof_description(&self) -> String {
		format!("{} bytes message", self.config.max_bytes)
	}

	fn log_inv_rate(&self) -> usize {
		self.config.log_inv_rate
	}

	fn print_params(&self) {
		let blocks = self.config.max_bytes.div_ceil(128);
		let params_list = vec![
			(
				"Circuit capacity".to_string(),
				format!("{} bytes ({} blocks × 128 bytes/block)", self.config.max_bytes, blocks),
			),
			(
				"Message length".to_string(),
				format!("{} bytes (using full capacity)", self.config.max_bytes),
			),
			("Log inverse rate".to_string(), self.config.log_inv_rate.to_string()),
		];
		print_benchmark_header("SHA-512", &params_list);
	}
}

fn bench_sha512_hash(c: &mut Criterion) {
	let benchmark = Sha512Benchmark::new();
	run_cs_benchmark(c, &benchmark, "sha512", &SHA512_PEAK_ALLOC);
}

criterion_group!(benches, bench_sha512_hash);
criterion_main!(benches);

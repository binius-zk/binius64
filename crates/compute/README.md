# `binius-compute`

Lazy compute backend abstraction for Binius64 provers.

`binius-compute` defines the `Compute<F>` trait so prover control flow (sumcheck rounds,
MLE-check interpolation, Fiat-Shamir transcripts) can be written once over scalar field elements
`F`, while delegating buffer storage and heavy multilinear kernels to a backend that may own a
separate memory space (such as GPU device memory).

## Execution Model

Operations on `Compute<F>` return a lazy `Self::Future<'a, T>` rather than executing eagerly.
Callers build pipelines with three combinators and synchronize explicitly:

- `join` / `join_all` compose independent futures that a backend may execute in parallel.
- `then` chains dependent work: over buffer handles (`FieldVec`), a device backend can enqueue
  the continuation without synchronizing with the host; over a device-computed scalar (`F`),
  entering the host closure requires a device-to-host sync.
- `exec` executes the composed future and returns its result.

Because futures borrow their input slices (`FieldSlice<'a>`, `WordSlice<'a>`) or column slices
(`&'a mut [Column<..>]`), Rust's borrow checker prevents host code from mutating or dropping a
buffer while a future referencing it is still in flight.

## Memory Model

Prover code never observes packed SIMD types (`PackedField`) or raw pointers into backend memory.
Each backend defines its own opaque owned and borrowed buffer types:

- `FieldVec` / `FieldSlice<'a>`: power-of-two length buffers of field elements `F`.
- `WordVec` / `WordSlice<'a>`: buffers of 64-bit `Word`s.
- `Column<FieldVec, FieldSlice<'a>>`: either `Owned(FieldVec)` (writable in place) or
  `Borrowed(FieldSlice<'a>)` (read-only view). A borrowed column is read in place during the
  first round and replaced with a fresh half-size `Owned` buffer on its first fold, avoiding an
  upfront copy.

Uploads (`copy_field_from_host`, `copy_words_from_host`) are eager. Downloads (`to_host`) and
single-column folds (`fold_highest_var`) consume a `Column` by value so a fold can pipe directly
into `to_host` inside a single `exec`.

## Core Operations

- `tensor_expand(point)`: computes the equality-indicator tensor (`eq_ind_partial_eval`).
- `inner_product(a, b)`: computes the inner product of two equal-length field slices.
- `evaluate_multilinear(mle, point)`: evaluates a multilinear at `point`.
- `fold_words(words, weights)`: folds each 64-bit word across its `Word::BITS` bits using
  `weights`, zero-padded to a power of two.
- `fold_highest_var(col, r)`: binds the highest variable of `col` to `r` and returns the
  half-size `FieldVec`.
- `fold_pair_map_reduce(cols, r, eq_point, compositions)`: the fused sumcheck / MLE-check round
  primitive.

## Sumcheck & MLE-Check Rounds

`fold_pair_map_reduce` optionally folds all columns by the previous round's challenge `r` and
evaluates a slice of `BoundComposition`s over every pair `(col[i], col[i + 2^(n-1)])` in a shared
map pass, optionally weighted by `eq(eq_point, i)`. Whether the fold is physically fused into the
map pass is up to the backend (for example, `SimdCompute` fuses the fold into eq-weighted chunks
above packing width).

Compositions are represented by a closed `Composition` enum paired with column indices in
`BoundComposition { composition, cols }`:

| Variant | Formula | Inputs | Degree |
| --- | --- | --- | --- |
| `Identity` | `x` | 1 | 1 |
| `BivariateProduct` | `a * b` | 2 | 2 |
| `MulConstraint` | `a * b - c` | 3 | 2 |
| `FracAddNumerator` | `a * d + b * c` | 4 | 2 |

Using a closed enum lets custom CPU and GPU backends dispatch directly to precompiled,
monomorphized kernels without runtime expression tracing or trait objects. Each composition
returns its sampled round evaluations (`[R(1)]` for degree 1, `[R(1), R(inf)]` for degree 2),
which the host interpolates with `binius_ip_prover::sumcheck::round_evals::RoundEvals`.

## Backends & Drivers

- `ReferenceCompute` (`src/reference.rs`): simple single-threaded scalar backend over `Vec<F>`.
  Other backends also import its scalar helpers as a reference fallback.
- `SimdCompute<P>` (`src/simd.rs`): multi-threaded packed-field backend over `FieldBuffer<P>`
  and Rayon. For eq-weighted rounds above packing width it fuses the previous round's fold into
  the chunked map pass, uses split-eq chunk reduction with `WideMul` accumulation, and dispatches
  once per chunk into monomorphized loops per `Composition`.
- Internal simulated device (`src/fake.rs`): crate-private arena backend kept to validate that
  the `Compute` API works cleanly with opaque device handles, single-exec rounds, and zero
  hidden syncs.
- `sumcheck::prove` (`src/sumcheck.rs`): generic plain sumcheck driver.
- `mlecheck::ComputeMleCheckProver` (`src/mlecheck.rs`): implements `MleCheckProver<F>` over
  any `Compute<F>` backend, compatible with `binius-ip-prover` batching and decorators.

## Testing & Benchmarking

```bash
cargo nextest run -p binius-compute
cargo bench -p binius-compute --bench mlecheck
```

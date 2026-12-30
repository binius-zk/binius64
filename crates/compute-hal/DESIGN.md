# Design B: lazy future combinators

Ops return `Self::Future<'a, T>` (a description of work). `join`, `join_all` and `then` compose them and
`exec` runs the pipeline. Every backend uses `Lazy<'a, T> = Box<dyn FnOnce() -> T + Send + 'a>`; SIMD's
`join`/`join_all` use rayon. FakeDevice runs ops inside `exec` and counts them; its "op log" is counters
only, not a replayable command buffer (a `then` closure needs the real result to continue).

Columns are owned by the host and borrowed by futures: read-only ops take `FieldSlice<'a>`,
consuming single-column ops (`fold_highest_var`, `to_host`) take `Column<FieldVec, FieldSlice<'a>>`
by value, and `fold_pair_map_reduce(cols, Option<r>, Option<eq_point>, compositions)` takes
`&'a mut [Column<..>]` (owned or lent) plus a slice of `BoundComposition`s, mirroring the real
prover's `map_reduce_with_fold`.

## Files

- `lib.rs`: `Compute` trait, `Column`, `Composition` enum, `BoundComposition`
- `mlecheck.rs`: `ComputeMleCheckProver`
- `sumcheck.rs`: `prove`, `read_folded`
- `reference.rs`: `ReferenceCompute` and shared scalar reference helpers
- `simd.rs` / `fake.rs`: SIMD and simulated-device backends
- `tests.rs` / `tests/mlecheck.rs` / `benches/mlecheck.rs`: tests and criterion bench

## API

```rust
pub enum Composition { Identity, BivariateProduct, MulConstraint, FracAddNumerator }
pub struct BoundComposition { pub composition: Composition, pub cols: Vec<usize> }
pub enum Column<V, S> { Owned(V), Borrowed(S) }   // Borrowed: read in place, folded into a fresh Owned

fn to_host<'a>(&self, v: Column<FieldVec, FieldSlice<'a>>) -> Future<'a, Vec<F>>;
fn evaluate_multilinear<'a>(&self, mle: FieldSlice<'a>, point: &'a [F]) -> Future<'a, F>;
fn fold_words<'a>(&self, words: WordSlice<'a>, weights: &[F; Word::BITS]) -> Future<'a, FieldVec>;
fn fold_highest_var<'a>(&self, col: Column<FieldVec, FieldSlice<'a>>, r: F) -> Future<'a, FieldVec>;
fn fold_pair_map_reduce<'a, 's: 'a>(&self, cols: &'a mut [Column<FieldVec, FieldSlice<'s>>],
	r: Option<F>, eq_point: Option<&'a [F]>, compositions: &'a [BoundComposition]) -> Future<'a, Vec<Vec<F>>>;
```

For each `BoundComposition`, `out[k][j] = sum_i eq(eq_point, i) * eval_j(lo_i, hi_i)` over the halved
hypercube (bit `k` of `i` pairs with `eq_point[k]`, like `eq_ind_partial_eval`); no eq when `None`.
All columns must have equal `log_len`.

- **Eq behind the backend.** Reference/Fake materialize the tensor. SIMD copies `SharedMleCheckProver::execute`:
  eq over the low `chunk_vars` (12) coordinates only, a rayon bisection tree over chunks, and a level-aware
  combine `lo + z (hi - lo)` with `z = eq_point[level]`. The driver passes `point[..n - 1 - round]`.
- **Monomorphized SIMD chunk evaluators with wide accumulation.** `SimdCompute` dispatches once per chunk on
  `Composition` into monomorphized inner loops (`eval_identity_eq`, `eval_quadratic_eq<P, N>`) mirroring
  `MultilinearEvalEvaluator` and `QuadraticMleEvaluator`: per chunk `P::wide_mul(comp_out, eq)` is accumulated
  in `<P as WideMul>::Output` registers and reduced once per chunk.
- **Point at infinity and interpolation.** Degree-1 compositions emit `[R(1)]` and degree-2 compositions emit
  `[R(1), R(inf)]`, interpolated directly via `binius_ip_prover::sumcheck::round_evals::RoundEvals`.
- **Multiple compositions, one pass.** Pass `&[BoundComposition]` to `fold_pair_map_reduce`; each entry pairs a
  `Composition` enum variant with its column indices, so mixed degree-1 and degree-2 claims share one pass with
  no trait-object or kernel-trait abstraction on `Compute`.

## The drivers protocol authors write

Plain sumcheck round: one op, one sync, nothing to thread.

```rust
let round = compute.fold_pair_map_reduce(&mut cols, challenges.last().copied(), None, &bound);
let [evals] = compute.exec(round).try_into().unwrap();
```

Gruen-factored MLE-check round (inside `ComputeMleCheckProver::execute`, verified by `binius_ip::mlecheck::verify`):
the same single op with `eq_point`, so the round is one launch and one sync, like the plain one.

```rust
let eq_point = &point[..n_vars - 1 - round];
let evals = compute.exec(compute.fold_pair_map_reduce(&mut cols, last_r, Some(eq_point), &compositions));
// Interpolate each claim via RoundEvals::interpolate_eq; the driver sends and samples r
```

## The port: `mlecheck::ComputeMleCheckProver`

Implements `binius_ip_prover::sumcheck::common::MleCheckProver<F>` exactly, so `prove_single_mlecheck`,
`batch_prove_mle`, `MleToSumCheckDecorator`, `PaddedSumcheckDecorator`, `Either` and
`batch_prove_and_write_evals` take it unchanged (no bound rejected it). `SharedMleCheckProver`'s pieces map as:

| real | here |
|---|---|
| `MleStore` columns | `Vec<Column<FieldVec, FieldSlice<'a>>>`, owned or lent |
| `EvaluatorGroup` + evaluators | `Vec<(F, BoundComposition)>` |
| `QuadraticMleEvaluator` | `BoundComposition::mul_constraint` / `bivariate_product` / `frac_add_numerator`, 2 slots |
| `MultilinearEvalEvaluator` | `BoundComposition::identity(col)`, 1 slot |
| `RoundState`, `buffered_challenge` | the same `RoundState`; `challenge: Option<F>` applied by the next fused op |
| `interpolate_eq` | `binius_ip_prover::sumcheck::round_evals::RoundEvals::interpolate_eq` |

`execute` = one `exec`; `fold` = bookkeeping only; `finish` = one `exec` (fold + read of the one-element columns).

### Borrowed columns: the API change

`Column<V, S>` is passed to `fold_pair_map_reduce` and `fold_highest_var`. A `Borrowed` column is read in place by
the kernel; its first fold writes a fresh half-size `Owned` buffer into the same slot (the real `Column::Borrowed`).
Round 1 has no fold, so a lent column is never copied before round 2. The slice lifetime `'s: 'a` is separate from
the op's borrow of the column slice: a GAT slice behind `&'a mut` is invariant, so `'s = 'a` would freeze the
columns for the whole proof.

Rejected: a read-only first-round op (`pair_map_reduce(&[FieldSlice])`) plus an out-of-place `fold_into` op. The
round-2 op needs the fresh buffers as `&mut` input to the same pass; chaining via `then` makes the closure own the
buffers while the next future borrows them (no lifetime works), and the other way costs a second `exec`.
`prove` still takes `Vec<FieldVec>` and wraps it.

## Transcript equality vs the real prover (`tests/mlecheck.rs`, all three backends)

Same inputs, `HasherChallenger<Sha256>`; asserts equal `finalize()` bytes, final evals and challenges.
- (a) single quadratic `a*b - c`, owned columns, n = 2, 8, 10 (below and above the SIMD width): equal.
- (b) quadratic + 3 `MultilinearEval` claims, last column lent (n = 1, 3, 8, 10, and n = 10 owned): equal;
  the lent column is unchanged afterwards.
- (c) `Either<quadratic, evals>` through `MleToSumCheckDecorator` + `PaddedSumcheckDecorator` (2 extra vars) +
  `batch_prove_and_write_evals`: equal for real/real, hal/hal, hal/real and real/hal.
- `prove_single_mlecheck` accepts one claim only; multi-claim (b) runs through `batch_prove_mle`.

## FakeDevice counts (n = 10)

A sync is an `exec` return; a hidden sync is a `then` closure run while a device-computed scalar
produced by its input future is pending (`inner_product`, `evaluate_multilinear`, reduction sums,
`to_host`). Hidden syncs were 0 in every exec.

| sumcheck | execs | launches per round exec | final exec launches | hidden | d2h elems | h2d elems |
|---|---|---|---|---|---|---|
| bivariate product (deg 2) | 11 | 1 (every round) | 2 | 0 | 22 | 2048 |
| Gruen mle-check (deg 2) | 11 | 1 (every round) | 3 | 0 | 23 | 3072 |
| port: quadratic + 3 evals, one lent column | 11 | 1 (every round, incl. the borrowed fold) | 3 | 0 | 53 | 3072 |

Per round the host receives `sum(comp.degree())` scalars. `fake_device_counts_hidden_sync` shows the
hidden-sync counter firing.

## What laziness buys when Fiat-Shamir forces a sync per round: little

Syncs are `n + 1` regardless. `then` cannot fuse (its closure is opaque until its input exists), so fusion needs an
explicit op, `fold_pair_map_reduce`. Futures still pay for `join`/`join_all` (setup, final reads), and `then` routes
handles for free on a device (over a device scalar it is a hidden sync, counted).

## Benchmark: `cargo bench -p binius-compute-hal --bench mlecheck`

`a * b - c` Gruen MLE-check, `OptimalPackedB128`, bench profile (thin LTO), no extra RUSTFLAGS (as the existing
benches). `ip_prover` is `SharedMleCheckProver` + `QuadraticMleEvaluator` (BufferPool); `hal_simd` is
`ComputeMleCheckProver` on `SimdCompute`, both through `prove_single_mlecheck`.
Median of criterion's estimate, same transcript type.

The numbers below are historical measurements from the earlier `PairKernel`/`Pick` prototype before
switching `SimdCompute` to monomorphized per-`Composition` chunk loops:

| n_vars | ip_prover | hal_simd | ratio |
|---|---|---|---|
| 16 | 10.5 ms | 11.1 ms | 1.06x |
| 20 | 63.8 ms | 66.5 ms | 1.04x |
| 22 | 219.5 ms | 226.7 ms | 1.03x |

Before fusing the fold into the map: 1.54x / 1.28x / 1.12x (16.4 / 80.8 / 246.7 ms).

The fold is fused into the map's read as in `MleStore::map_reduce_with_fold` (`fold_pair_map_reduce_fused`): each
column is a deferred `[lo, hi]` pair of segments split alongside the chunk tree, folded in place (owned, then truncated)
or into a fresh buffer (borrowed, which becomes owned). Chunking matches the real prover (`MAX_CHUNK_VARS = 12`,
`chunk_vars = (n - 1).min(12.max(LOG_WIDTH))`, rayon bisection, one accumulator Vec per chunk). It fell back to
fold-then-map below `LOG_WIDTH`. That one change bought the whole gain; replacing `PairKernel`/`Pick` with
monomorphized chunk evaluators further removes per-element scratch copies and column gather.

## Pain points

1. **GAT early/late lifetime binding (E0195):** `where Self: 'a` on every op taking a `FieldSlice<'a>`.
2. **`evaluate_multilinear` stays a required op:** the `then` closure owns the eq tensor, so no slice of it outlives it.
3. `then` is a host closure ("does not read data" is a convention); closures must be `Send`.

## Deviations from the spec

- `prove_mlecheck` is gone, superseded by the port.
- Dropped as unused: `alloc_*`, `copy_words_to_host`, `WordSliceMut`, `FieldSliceMut`, `ready`, `map`; `pair_map_reduce`
  is `fold_pair_map_reduce` with `r = None`.
- `Compute<F>` has `F` as a type parameter; SIMD calls `BitAxisFolder` (`binius-prover` dependency).
- `binius-ip-prover` is a regular dependency now (the port implements its trait).

## Known gaps before migration

- `Column::SplitHalf` is not ported: a third `Column` variant and a half-view in every backend, over 30 lines.
- `into_shared_sumcheck`, `add_evaluator`, `store_mut` (growing the store after construction) are not ported.
- Eq chunk rebuilt per round. The fused fold needs `eq_point`; without it fold and map are two passes.
- `InfCube` is not covered.
- `SimdCompute<P, A: Allocator>` should use `BufferPool`; buffers are plain `Vec`s now.
- Bespoke ops (shift, univariate skip, intmul switchover, sparse-dense) and Merkle/FRI memory are not modelled.

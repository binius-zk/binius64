# `binius-compute-fast`

Packed-field SIMD and Rayon CPU backend for [`binius-compute`](../compute).

`binius-compute-fast` provides `FastCompute<P>`, a multi-threaded `Compute<P::Scalar>`
implementation backed by `FieldBuffer<P>` and Rayon.

## Design

- **Packed buffers:** `FieldVec` is `FieldBuffer<P>` and `FieldSlice<'a>` is `FieldSlice<'a, P>`.
- **Parallel combinators:** `join` uses `rayon::join` and `join_all` uses Rayon parallel
  iterators.
- **Fused eq-weighted rounds:** For `fold_pair_map_reduce` with both `r` and `eq_point` above
  packing width (`P::LOG_WIDTH`), `FastCompute` fuses the previous round's fold directly into
  each chunk read, expands only the low `chunk_vars` equality-indicator coordinates, combines
  chunk sums across a Rayon bisection tree, and accumulates products with `WideMul` reduced once
  per chunk.
- **Monomorphized composition loops:** Each chunk dispatches once on `Composition` into
  monomorphized loops (`Identity`, `BivariateProduct`, `MulConstraint`, `FracAddNumerator`).
- **Word folding:** `fold_words` delegates to `binius_prover::fold_word::BitAxisFolder`.

## Testing & Benchmarking

```bash
cargo nextest run -p binius-compute-fast
cargo bench -p binius-compute-fast
```

Individual operation benchmarks: `tensor_expand`, `inner_product`, `evaluate_multilinear`,
`fold_words`, `fold_highest_var`, `fold_pair_map_reduce`, `host_transfers`, and end-to-end
`mlecheck`.

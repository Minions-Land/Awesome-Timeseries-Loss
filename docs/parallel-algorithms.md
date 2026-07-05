# Parallel Algorithms

The large-scale workflow is designed around GPU batches:

```text
variables -> variable batches -> CUDA devices -> candidate chunks -> score chunks
```

The scorer never needs to keep all candidate scores in memory. It streams:

```text
sum[M]
sumsq[M]
outer[M,M]
```

and reconstructs covariance/correlation at the end.

## Scaling Knobs

- `--samples`: number of candidate forecast paths.
- `--chunk-size`: GPU candidate chunk size.
- `--variable-batch-size`: variables per subprocess batch.
- `--devices`: `auto` or explicit CUDA device list.
- `--batch-jobs`: concurrent scorer subprocesses.
- `--store-scores-limit`: optional sample-score retention for debugging.

For the full design note, see `agentic_skill/references/parallel-algorithms.md`.

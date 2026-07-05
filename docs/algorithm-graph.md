# Algorithm Graph

The loss-bank landscape engine computes a large family of losses through shared GPU intermediates.

The important invariant is:

```text
loss_algorithm_graph.json["feature_order"][i] == loss_landscape.json["features"][i]
```

This makes the correlation matrix index stable and agent-readable.

## Execution Flow

```text
training windows
  -> variable-wise q05/q95 support
  -> bucket grid
  -> QMC candidate paths in 0-order space
  -> shared views
       -1: cumsum(path)
        0: path
       +1: diff(anchor, path)
       freq: rFFT(path)
  -> shared statistics
       moments, sorted CDFs, FFT moments, histograms, filterbanks
  -> loss families
  -> score chunks B x M
  -> streamed correlation and selection
```

## Why DAG Instead of Independent Loss Calls

Many losses share the same expensive intermediates:

- MSE and RMSE share pointwise squared error moments.
- MAE and pinball losses share sorted-CDF/prefix-sum tables.
- Frequency losses share FFT candidate and label moments.
- Patch losses share pooled path summaries.
- DILATE-style proxies share alignment/downsampled shape nodes.

The DAG gives a computation order that can be parallelized on GPU and reused by agents.

For the full original note, see `agentic_skill/references/algorithm-graph.md`.

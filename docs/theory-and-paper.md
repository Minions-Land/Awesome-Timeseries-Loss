# Theory and Paper Notes

The method has two approximation terms:

```text
total error = discretization error + sampling error
```

Variable-wise buckets control discretization error. Monte Carlo or quasi-Monte Carlo sampling controls landscape-statistic estimation error.

The paper-facing claim is:

```text
training with selected orthogonal loss axes improves forecast quality compared with single-loss or manually combined objectives
```

The experimental proof should report:

- forecasting metrics;
- visualization quality;
- per-variable loss selections;
- loss-correlation heatmaps;
- Pareto-front or hypervolume contribution;
- ablations over the selected loss set.

For the full notes, see `agentic_skill/references/theory-and-paper.md`.

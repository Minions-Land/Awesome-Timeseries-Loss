# Loss Catalog

The repository tracks losses by computational family rather than by paper name alone.

## Core Families

- Point distance: MSE, MAE, RMSE, Huber-style variants.
- Quantile/calibration: pinball and distribution-aware losses.
- Direction and dynamics: difference MSE, cosine, direction, correlation.
- Integral/cumulative: cumsum losses for drift and low-frequency bias.
- Frequency: FreDF-style FFT losses, amplitude/phase/band objectives.
- Transform: TransDF/Time-o1-style component alignment.
- Quadratic: QDF-style weighted quadratic path losses.
- Decomposition: DBLoss-style trend/seasonal objectives.
- Alignment: Soft-DTW and DILATE-style shape/time proxies.
- Distribution: Wasserstein, Sinkhorn, histogram KL, sliced projections.

## Selection Rule

Do not train every loss. Use the landscape to find a compact set with low internal correlation, low top-k overlap, and meaningful Pareto contribution.

For the full catalog, see `agentic_skill/references/loss-catalog.md`.

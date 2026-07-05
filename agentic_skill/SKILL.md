---
name: multi-order-loss-landscape
description: Discover orthogonal loss axes for time-series forecasting with variable-wise q05/q95 buckets, -1/0/+1 order transforms, Monte Carlo or quasi-Monte Carlo loss-landscape analysis, Pareto selection, and stop-gradient normalized multi-objective training. Use when choosing losses, analyzing log-return/difference/cumsum objectives, designing multi-objective optimization, or preparing paper-quality theory and experiments for ModernTSF.
---

# Multi-Order Loss Landscape

Use this skill to turn loss selection for time-series forecasting into a data-driven workflow:
sample candidate prediction paths in the model's final 0-order target space, map them to
`-1/0/+1` order spaces, estimate loss orthogonality, select representative objectives, and train
with stop-gradient normalized multi-objective losses.

## Core Contract

Keep the final metric space fixed. Models may train with transformed losses, but validation/test
must be evaluated in the benchmark's target space.

Analyze variable-wise. For each variable/channel, estimate `q05/q95` from the training set, create
candidate buckets between them, and run the landscape analysis separately before aggregating.

Generate candidates in 0-order space:

```text
y_hat in R^(pred_len)
T_-1(y_hat) = cumsum(y_hat)
T_0(y_hat)  = y_hat
T_+1(y_hat) = diff(anchor, y_hat)
```

Compute loss features for each order, such as MSE, MAE, correlation/rank, direction, std gap,
Wasserstein, KL, or probabilistic scores. Then estimate:

```text
correlation matrix
top-k overlap matrix
Pareto front / hypervolume
selected orthogonal loss axes
```

## Reusable Script

Use `multi_order_landscape.py` for a first-pass Monte Carlo landscape. Run it with a Python environment
that has `numpy` installed, such as the project environment or `/opt/anaconda3/bin/python` on this
machine:

```bash
/opt/anaconda3/bin/python .agents/skills/multi-order-loss-landscape/scripts/multi_order_landscape.py \
  --demo --samples 5000 --bucket-count 11 --out /tmp/multi_order_landscape.json
```

For real data, provide a `.npz` with `y` shaped `(num_windows, pred_len, num_variables)` and
optionally `anchor` shaped `(num_windows, num_variables)`:

```bash
/opt/anaconda3/bin/python .agents/skills/multi-order-loss-landscape/scripts/multi_order_landscape.py \
  --npz /path/to/train_windows.npz --y-key y --anchor-key anchor \
  --samples 20000 --bucket-count 11 --out /tmp/multi_order_landscape.json
```

Use `--epsilon <value>` instead of `--bucket-count` when the analysis should be controlled by
bucket precision. The script caps per-variable bucket count with `--max-bucket-count` to keep
long-horizon sampling practical.

Use `table_factorized_landscape.py` when scaling up. It precomputes loss tables over training
windows and scores candidate paths with lookup/gather reductions, which is the intended route for
GPU implementation:

```bash
/opt/anaconda3/bin/python .agents/skills/multi-order-loss-landscape/scripts/table_factorized_landscape.py \
  --demo --samples 50000 --bucket-count 11 --out /tmp/table_factorized_landscape.json
```

Use `torch_table_factorized_landscape.py` for the production GPU path. It requires a PyTorch CUDA
environment and keeps sampled scoring in `chunk x horizon` tensors, not
`samples x windows x horizon` tensors. On this machine, `/root/.venvs/modernopt-cu124/bin/python`
has `torch==2.6.0+cu124` and sees all 8 NVIDIA H20 GPUs:

```bash
/root/.venvs/modernopt-cu124/bin/python \
  .agents/skills/multi-order-loss-landscape/scripts/torch_table_factorized_landscape.py \
  --npz /path/to/train_windows.npz \
  --samples 1000000 --bucket-count 11 --chunk-size 131072 \
  --out /tmp/gpu_loss_landscape.json
```

The GPU script currently includes local table losses (`0` MSE/MAE/Huber/direction, peak-weighted
MSE, `+1` MSE/MAE/direction, `-1` MSE), plus scalable sampled-transform proxies for FreDF-style
frequency loss (`freq:low_mse`, `freq:high_mse`) and DBLoss-style EMA decomposition
(`ema_trend:mse`, `ema_seasonal:mse`).

Use `torch_loss_bank_landscape.py` when the task is to analyze a broad loss candidate bank across
all requested views. It samples in 0-order space and evaluates the candidate path in four views:
`-1`, `0`, `+1`, and `freq(0)`. The default bank has 70 features:

```text
3 time-domain views x 20 metrics = 60
frequency view x 10 metrics      = 10
total                            = 70
```

Example:

```bash
/root/.venvs/modernopt-cu124/bin/python \
  .agents/skills/multi-order-loss-landscape/scripts/torch_loss_bank_landscape.py \
  --npz /path/to/train_windows.npz \
  --samples 1000000 --bucket-count 11 --chunk-size 16384 \
  --store-scores-limit 0 \
  --out /tmp/expanded_loss_bank_landscape.json
```

The 20 time-domain metrics are:

```text
mse, rmse, mae, pinball_q10, pinball_q50, pinball_q90,
direction_loss, corr_loss, cosine_loss, mean_gap, std_gap, energy_gap,
wasserstein_proxy, hist_kl, patch_mean_mse, patch_std_gap,
haar_mse, lowpass_mse, highpass_mse, var_weighted_mse
```

The 10 frequency metrics are:

```text
full_mse, dc_mse, low_mse, high_mse,
mag_full_mse, mag_low_mse, mag_high_mse,
phase_cos_loss, centroid_gap, entropy_gap
```

If an existing dataset loader is easier, adapt the script's `load_arrays` path rather than changing
the workflow. Keep candidate generation and transforms identical so results are comparable.

Use `loss_landscape_workflow.py` for the end-to-end ModernTSF workflow. It reads dataset TOML files,
builds train-only windows, generates the loss Algorithm Graph, runs the GPU scorer, batches variables
for large-channel datasets, and writes merged results plus a Markdown summary:

```bash
/root/.venvs/modernopt-cu124/bin/python \
  .agents/skills/multi-order-loss-landscape/scripts/loss_landscape_workflow.py \
  --dataset-config configs/datasets/etth1.toml \
  --data-root /tmp/modern_tsf_common8 \
  --run-id etth1_loss_bank_100k \
  --samples 100000 --chunk-size 8192 \
  --variable-batch-size 64 \
  --store-scores-limit 0 \
  --out-root work_dirs/_loss_landscape_workflow
```

Run the common 8 long-term datasets with:

```bash
/root/.venvs/modernopt-cu124/bin/python \
  .agents/skills/multi-order-loss-landscape/scripts/loss_landscape_workflow.py \
  --common8 --data-root /tmp/modern_tsf_common8 \
  --run-id common8_100k \
  --samples 100000 --chunk-size 8192 \
  --variable-batch-size 64 \
  --store-scores-limit 0
```

Hot-swap loss/order axes through:

```text
--orders=-1,0,1,2
--time-losses=mse,rmse,mae,corr_loss,std_gap
--freq-losses=low_mse,mag_low_mse
--loss-registry .agents/skills/multi-order-loss-landscape/registries/loss_bank_core.json
--include-advanced
```

Run variable batches across multiple GPUs with:

```text
--devices auto
--batch-jobs 8
```

`--devices auto` resolves all visible CUDA devices (`cuda:0,cuda:1,...`) and assigns variable
batches round-robin. Use an explicit list such as `--devices cuda:0,cuda:1` when only a subset
should be used. `--batch-jobs` controls concurrent scorer subprocesses; the default is the number
of resolved devices.

The workflow skips existing `loss_landscape_batch*.json` files and rebuilds the merged
`loss_landscape.json`, so interrupted large runs can be resumed by rerunning the same command.
Use `--keep-windows` only when debugging intermediate train-window NPZ files.

The generated DAG is the scorer contract. `loss_landscape_workflow.py` writes
`loss_algorithm_graph.json` first and passes it to `torch_loss_bank_landscape.py` as
`--algorithm-graph`; the scorer then uses `feature_order` from that DAG as the authoritative loss
index order. Correlation matrix rows/columns therefore always refer to
`loss_algorithm_graph.json["feature_order"][i]`.

Register losses in `registries/loss_bank_core.json`. The DAG generator and GPU scorer both read
this registry, so `all` expands from the same source of truth. Adding a new implemented loss means:

1. add a registry row with `implemented: true`;
2. add its GPU computation to `torch_loss_bank_landscape.py` in the matching computation family;
3. run the hot-swap smoke below and confirm the DAG `feature_order` matches result `features`.

Advanced rows use GPU proxy kernels in the current scorer:

```text
quad:qdf_lowrank_mse
transform:top_component_mse
transform:top_component_mae
cp:filterbank_mse
cp:filterbank_corr_loss
align:soft_dtw_proto
align:dilate_shape_proto
align:dilate_time_proto
dist:sliced_wasserstein
dist:sinkhorn_proto
```

These are scalable proxies designed for landscape/correlation analysis. Use
`--advanced-exact-softdtw` for the prototype Soft-DTW feature when the downsampled alignment length
is small enough. Exact full-window Soft-DTW / Sinkhorn over all training windows remains a later
kernel replacement, not the default large-scale path.

Refresh existing merged JSONs without rerunning GPU scoring:

```bash
PYTHONDONTWRITEBYTECODE=1 /root/.venvs/modernopt-cu124/bin/python \
  .agents/skills/multi-order-loss-landscape/scripts/refresh_landscape_recommendations.py \
  work_dirs/_loss_landscape_workflow/<run>/<dataset>/loss_landscape.json \
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
  --batch-jobs 8 --variable-batch-size 64 --rewrite-summary
```

## Workflow

1. **Prepare train windows**
   - Build `y_train_windows: (N, H, C)`.
   - Build `anchor: (N, C)` from the last input value before each forecast window.
   - Use only training data for quantiles, buckets, and landscape estimation.

2. **Build variable-wise buckets**
   - For each variable `c`, compute `q05_c`, `q95_c`.
   - Use either `bucket_count` or epsilon:
     `K_c ~= (q95_c - q05_c) / epsilon_c`.
   - In the script, pass `--epsilon <value>` to derive `K_c` from q05/q95, or pass
     `--bucket-count <K>` for a fixed per-variable count.
   - Include zero when meaningful, especially for return-like targets.

3. **Sample candidate paths**
   - Exact enumeration is acceptable only for tiny `K^H`.
   - For long-term horizons use Latin-hypercube or randomized quasi-Monte Carlo style sampling.
   - Mix broad coverage with baseline-near and truth-near samples when diagnosing model-realistic
     behavior.

4. **Compute multi-order loss vectors**
   - For every candidate `y_hat`, compute losses on `T_-1`, `T_0`, and `T_+1`.
   - Normalize/clamp loss feature values before estimating correlations when tails dominate.

5. **Select loss axes**
   - Treat `|corr| >= 0.75` as likely redundancy unless domain evidence says otherwise.
   - Prefer one representative per axis: e.g. `0:MSE`, `0:IC`, `+1:MSE`, `0:std_gap`.
   - Use top-k overlap and Pareto front membership to distinguish complementarity from noise.

6. **Train with stop-gradient normalized losses**

```text
scale_i = stopgrad(EMA(|L_i|))
L_total = sum_i w_i * L_i / scale_i
```

Start with the benchmark's main 0-order loss at weight `1.0` and sweep auxiliary weights:

```text
0.05, 0.1, 0.2, 0.5, 1.0
```

7. **Validate with metrics and visualizations**
   - Report final benchmark metrics in target space.
   - Report the auxiliary order metrics used by the landscape.
   - Visualize `0`-order paths, `+1` differences, `-1` cumulative paths, prediction variance, and
     selected examples from Pareto-improved runs.

## Theory and Paper Writing

Read `references/theory-and-paper.md` when writing method sections, proofs, or experiment plans.
It contains:

- finite-grid problem formulation;
- discretization error claim `O(epsilon)` under Lipschitz losses;
- Monte Carlo / finite-population concentration arguments;
- correlation, top-k overlap, and Pareto stability conditions;
- suggested paper claims and ablations.

Read `references/parallel-algorithms.md` before implementing large-scale ETTh1/ETT/finance runs.
It gives the GPU/QMC/transfer-matrix design that avoids materializing
`samples x windows x horizon` tensors.

Read `references/loss-catalog.md` before deciding which loss families to include. It catalogs
recent and classic time-series forecasting losses such as FreDF, DBLoss, PSLoss, DILATE,
TILDE-Q, DistDF, Time-o1/TransDF, QDF, and CP Loss, and maps each one to the scalable
landscape computation family it requires.

Read `references/algorithm-graph.md` before implementing or extending GPU loss-bank kernels. It
defines the workflow DAG, shared intermediate tensors, dependency order, stable loss index order,
and matrix plans for Soft-DTW/DILATE, DistDF/Sinkhorn, CP Loss, QDF, and TransDF-style losses.
Generate the machine-readable DAG with:

```bash
python .agents/skills/multi-order-loss-landscape/scripts/loss_algorithm_graph.py \
  --include-advanced --out /tmp/loss_algorithm_graph.json
```

The advanced losses are currently DAG slots / matrix-computation plans unless a concrete kernel has
already been added to `torch_loss_bank_landscape.py`. Treat Soft-DTW, DILATE, DistDF/Sinkhorn, CP,
QDF, and TransDF as explicit extension points, not as silently available exact losses.

## Decision Rules

Do not optimize a transformed loss alone unless the final metric lives in that transformed space.
For standard long-horizon forecasting, `0 + +1` is the first candidate family to test.

Do not include `-1` by default. Add cumsum/path losses only if the landscape shows they are a
stable, non-redundant axis and training confirms they do not amplify drift.

Do not stack redundant losses such as `MSE + RMSE + MAE` without a reason. Use the landscape to
choose representatives.

For low-SNR or return-like targets, treat MSE as calibration, not skill. Add rank/correlation,
direction, and anti-collapse terms such as std gap when the landscape shows amplitude losses are
zero-baseline dominated.

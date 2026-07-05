# Awesome Timeseries Loss

> A GPU-first, agentic workflow for discovering which time-series losses are redundant, orthogonal, or worth combining.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![GPU](https://img.shields.io/badge/GPU-PyTorch%20CUDA-green)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-black)](LICENSE)

Most forecasting projects still choose losses by habit: MSE, MAE, maybe a frequency loss, maybe a shape loss. This repository turns that into a measurable workflow.

The core idea is simple:

1. sample candidate forecast paths in the ordinary 0-order prediction space;
2. view the same paths through `-1` cumulative, `0` value, `+1` difference, and frequency spaces;
3. compute a large bank of loss features through a shared Algorithm Graph;
4. estimate correlation, redundancy, top-k overlap, and Pareto contribution;
5. train with a small orthogonal loss set using stop-gradient normalized multi-objective optimization.

This is not just a catalog of losses. It is an executable workflow for building a loss-selection agent.

## Why This Exists

Long-term time-series forecasting has many plausible objectives:

- point calibration: MSE, MAE, RMSE, Huber, quantile losses;
- dynamics: difference/slope losses, direction losses, correlation losses;
- integral behavior: cumulative path drift and low-frequency bias;
- frequency structure: amplitude, low-band, high-band, phase, spectral entropy;
- shape and alignment: Soft-DTW, DILATE-style timing/shape separation;
- distribution structure: histogram, Wasserstein, Sinkhorn-style proxies;
- decomposition: trend/seasonal objectives such as DBLoss-style losses;
- label-correlation objectives: FreDF, TransDF/Time-o1, QDF-style axes.

The hard part is not listing them. The hard part is answering:

> For this dataset, this variable, and this horizon, which losses are actually different?

Awesome Timeseries Loss answers that by estimating a variable-wise loss landscape from the training set.

## Current Result Snapshot

The included workflow has already been used for an All80 Common8 run:

```text
datasets:                         ETTh1, ETTh2, ETTm1, ETTm2, Weather, Solar, Traffic, Electricity
variables analyzed:               1369
sampled candidate paths:           100000 per run setting
loss features:                     80
GPU execution:                     8 CUDA devices
mean |corr| across all features:   0.2847
mean |corr| inside selected sets:  0.0566
```

The most stable axes were:

```text
0:mse
1:mse
freq:low_mse
align:dilate_time_proto
```

Interpretation:

- `0:mse` captures value-space numerical calibration.
- `1:mse` captures local dynamics and slope consistency.
- `freq:low_mse` captures trend and low-frequency structure.
- `align:dilate_time_proto` captures phase drift and temporal misalignment.

Recommended initial training objective:

```text
L_total = sum_i w_i * L_i / stopgrad(EMA(abs(L_i)))

0:mse                    1.0
1:mse                    0.2
freq:low_mse             0.2
align:dilate_time_proto  0.2
```

## Repository Layout

```text
.
├── agentic_skill/                 # reusable agent skill, scripts, registry, references
│   ├── SKILL.md
│   ├── registries/loss_bank_core.json
│   ├── references/
│   │   ├── algorithm-graph.md
│   │   ├── loss-catalog.md
│   │   ├── parallel-algorithms.md
│   │   └── theory-and-paper.md
│   └── scripts/
│       ├── loss_algorithm_graph.py
│       ├── torch_loss_bank_landscape.py
│       ├── loss_landscape_workflow.py
│       └── refresh_landscape_recommendations.py
├── src/awesome_timeseries_loss/    # thin package wrappers and console entry points
├── configs/                        # reusable workflow presets
├── docs/                           # standalone method documentation
├── examples/                       # tiny smoke-test data generator
└── results/                        # local outputs, ignored by git
```

## Install

For CPU utilities:

```bash
pip install -e .
```

For GPU loss-landscape scoring:

```bash
pip install -e ".[gpu]"
```

The GPU path expects a PyTorch CUDA environment. The scripts stream candidate chunks and do not materialize `samples x windows x horizon` tensors.

## Quickstart

Create a tiny example dataset:

```bash
python examples/npz_quickstart.py
```

Generate the loss Algorithm Graph:

```bash
python agentic_skill/scripts/loss_algorithm_graph.py \
  --loss-registry agentic_skill/registries/loss_bank_core.json \
  --include-advanced \
  --out results/loss_algorithm_graph.json
```

Run the GPU loss-bank scorer:

```bash
python agentic_skill/scripts/torch_loss_bank_landscape.py \
  --npz examples/tiny_train_windows.npz \
  --samples 4096 \
  --bucket-count 11 \
  --chunk-size 1024 \
  --include-advanced \
  --algorithm-graph results/loss_algorithm_graph.json \
  --out results/tiny_loss_landscape.json
```

Or use the console entry points:

```bash
atl-graph --include-advanced --out results/loss_algorithm_graph.json
atl-loss-bank --npz examples/tiny_train_windows.npz --samples 4096 --out results/tiny_loss_landscape.json
```

## The Algorithm Graph

The workflow is DAG-driven. Losses are not evaluated independently.

```text
candidate buckets
  -> sampled 0-order paths
  -> shared views: -1 / 0 / +1 / freq(0)
  -> shared moments, transforms, histograms, filterbanks, FFTs
  -> loss features
  -> streamed correlation moments
  -> orthogonal loss selection
```

The stable score tensor is:

```text
score_chunk: B x M
```

where `B` is the GPU candidate chunk size and `M` is the loss feature count.

Correlation is streamed:

```text
sum[M]      += score_chunk.sum(dim=0)
outer[M,M] += score_chunk.T @ score_chunk
corr[M,M]  = cov / sqrt(var_i * var_j)
```

That gives a stable feature index without storing all scores.

## Loss Bank

The default All80 bank contains:

```text
70 core features:
  3 time-domain views x 20 metrics = 60
  frequency view x 10 metrics      = 10

10 advanced GPU proxy features:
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

Time-domain metrics:

```text
mse, rmse, mae,
pinball_q10, pinball_q50, pinball_q90,
direction_loss, corr_loss, cosine_loss,
mean_gap, std_gap, energy_gap,
wasserstein_proxy, hist_kl,
patch_mean_mse, patch_std_gap,
haar_mse, lowpass_mse, highpass_mse,
var_weighted_mse
```

Frequency metrics:

```text
full_mse, dc_mse, low_mse, high_mse,
mag_full_mse, mag_low_mse, mag_high_mse,
phase_cos_loss, centroid_gap, entropy_gap
```

Advanced features are scalable proxies for landscape analysis. Exact full-window Soft-DTW and Sinkhorn are intentionally not the default large-scale path; they should be used as small-scale validation kernels or later replacements.

## Variable-Wise Workflow

For each variable/channel:

1. compute `q05` and `q95` from the training set only;
2. build a bucket grid between the quantiles, controlled by `epsilon` or `bucket_count`;
3. sample candidate paths in 0-order space with Monte Carlo or QMC;
4. transform each candidate into `-1`, `0`, `+1`, and `freq(0)` views;
5. compute all loss features through the DAG;
6. estimate correlation, top-k overlap, and Pareto structure;
7. select a compact orthogonal loss set for training.

This keeps final benchmark evaluation in the original target space while letting training objectives inspect richer structure.

## Multi-GPU Scaling

For large-channel datasets:

```bash
python agentic_skill/scripts/loss_landscape_workflow.py \
  --dataset-config path/to/dataset.toml \
  --data-root path/to/data \
  --run-id my_loss_landscape \
  --samples 100000 \
  --chunk-size 8192 \
  --variable-batch-size 64 \
  --devices auto \
  --batch-jobs 8 \
  --include-advanced \
  --out-root results/workflow
```

`--devices auto` resolves visible CUDA devices and assigns variable batches round-robin. `--batch-jobs` controls concurrent scorer subprocesses.

## Paper Direction

The method supports a clean research claim:

> Orthogonal loss discovery from the training-set loss landscape produces multi-objective training losses that improve forecasting metrics and visual fidelity versus conventional single-loss or hand-composed objectives.

The proof and experiment package should include:

- discretization error from variable-wise buckets;
- Monte Carlo/QMC estimation error for loss correlation;
- DAG complexity versus naive per-loss computation;
- Pareto-front improvement from orthogonal objectives;
- metric and visualization ablations across datasets and variables.

See:

- [Algorithm Graph](docs/algorithm-graph.md)
- [Loss Catalog](docs/loss-catalog.md)
- [Parallel Algorithms](docs/parallel-algorithms.md)
- [Theory and Paper Notes](docs/theory-and-paper.md)

## Agentic Reuse

The `agentic_skill/` folder is intentionally kept as a portable skill. An agent can read `agentic_skill/SKILL.md`, call the scripts, update the registry, and reuse the method without knowing the original project where it was developed.

The central contract is:

```text
registry -> DAG feature_order -> GPU scorer -> correlation matrix -> selected loss set
```

Any new loss should be added by:

1. registering it in `agentic_skill/registries/loss_bank_core.json`;
2. adding its shared-computation family to the GPU scorer;
3. regenerating the Algorithm Graph;
4. confirming `feature_order` matches the result `features`.

## Status

Implemented:

- standalone agentic skill;
- variable-wise bucket/QMC workflow;
- All80 loss bank;
- DAG feature-order contract;
- GPU scorer with streamed correlation moments;
- multi-GPU batch workflow;
- paper-facing references and theory notes.

Next:

- plug selected losses into training loops;
- run end-to-end metric and visualization ablations;
- add exact validation kernels for advanced proxy losses;
- expand literature-backed loss registry as new time-series loss papers appear.

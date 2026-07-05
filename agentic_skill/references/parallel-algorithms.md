# Parallel Algorithms for Multi-Order Loss Landscapes

Use this note before scaling the workflow to long horizons, many variables, or finance panels.
The core goal is to estimate loss geometry over a huge bucketized path space without explicitly
enumerating `K^H` paths or materializing `samples x windows x horizon` tensors.

## 0. Engineering Target

The immediate research/engineering problem is:

```text
Develop a large-scale GPU-parallel algorithm that estimates multi-order, multi-loss landscape
statistics over variable-wise bucketized forecast-path spaces, with controllable approximation
error and without explicit enumeration.
```

The algorithm must support:

```text
variable-wise q05/q95 or epsilon grids
long horizons H in 96/192/336/720
many variables/channels/tickers
candidate counts S from 1e5 to 1e8
loss families beyond MSE/MAE, including frequency, decomposition, patch, alignment, and OT losses
correlation / top-k overlap / Pareto / hypervolume outputs
sample-doubling and exact-small-H validation
```

Non-goal for this stage:

```text
Do not start by training models.
Do not implement every loss as a training loss first.
Do not materialize S x N x H tensors.
```

The scalable algorithm is the blocker that makes the whole agentic workflow practical.

## 1. Computational Problem

For one variable, training windows are:

```text
y[n, t],        n = 1..N, t = 1..H
anchor[n]
bucket values b[k], k = 1..K
candidate path x[t] in {b[1], ..., b[K]}
```

Naive sampled computation evaluates every sampled path against every training window:

```text
O(S * N * H * M)
```

and often materializes tensors shaped:

```text
S x N x H
```

This is the wrong scaling target. The scalable target is to precompute sufficient loss tables over
`N`, then evaluate sampled or DP paths with `O(S * H * M)` or exact transfer-matrix complexity.

## 2. Existing Ideas to Reuse

Do not reinvent these components:

- **QMC / low-discrepancy sampling**: use Sobol, Latin hypercube, or stratified sampling for broad
  high-dimensional coverage. PyTorch has `torch.quasirandom.SobolEngine`; SciPy has
  `scipy.stats.qmc.Sobol` and `LatinHypercube`.
- **Transfer matrix / forward algorithm**: use dynamic programming over path states instead of
  explicit path enumeration when losses decompose into local potentials. This is the same
  organizing idea as HMM forward algorithms and statistical-physics transfer matrices.
- **GPU non-dominated sorting**: Pareto selection is a known bottleneck in multi-objective
  optimization. Use blockwise dominance checks, 2D sorting shortcuts, epsilon archives, or
  published GPU-BOS / parallel non-dominated sorting ideas rather than all-pairs Python loops.

Useful references to search/read:

```text
PyTorch SobolEngine documentation
SciPy scipy.stats.qmc Sobol / LatinHypercube documentation
HMM forward algorithm / sum-product dynamic programming
transfer matrix method for partition functions
GPU-BOS or parallel best-order-sort for non-dominated sorting
NSGA-II / non-dominated sorting literature
```

## 3. Key Reparameterization: Loss Tables

Many losses can be precomputed as bucket lookup tables by averaging over training windows first.

### 3.1 0-Order Point Losses

For candidate value `b[k]` at horizon step `t`:

```text
U_0_mse[t,k] = mean_n (b[k] - y[n,t])^2
U_0_mae[t,k] = mean_n |b[k] - y[n,t]|
U_0_dir[t,k] = 1 - mean_n 1[sign(b[k]) = sign(y[n,t])]
```

Then for a sampled path with bucket indices `i[t]`:

```text
L_0_mse(path) = mean_t U_0_mse[t, i[t]]
```

This removes the `N` dimension from sampled scoring.

For MSE, an even cheaper formula exists:

```text
mean_n (x_t - y[n,t])^2 = x_t^2 - 2 x_t mean_n y[n,t] + mean_n y[n,t]^2.
```

### 3.2 +1 Difference Losses

For the first step:

```text
D_y[n,1] = y[n,1] - anchor[n]
D_x[1]   = b[k] - anchor[n]        # anchor varies across windows
```

Precompute unary first-step table:

```text
U_1_mse[1,k] = mean_n ((b[k] - anchor[n]) - (y[n,1] - anchor[n]))^2
             = mean_n (b[k] - y[n,1])^2
```

For `t > 1`, difference depends on adjacent bucket pair:

```text
D_x[t] = b[k_cur] - b[k_prev]
D_y[n,t] = y[n,t] - y[n,t-1]
P_1_mse[t,k_prev,k_cur] = mean_n (D_x[t] - D_y[n,t])^2
```

Then:

```text
L_+1(path) =
  U_1[1, i[1]] + sum_{t=2..H} P_1[t, i[t-1], i[t]].
```

This is a first-order Markov / pairwise potential. It is exactly what transfer matrices handle.

### 3.3 -1 Cumulative Losses

If buckets are uniform with precision `epsilon`, represent bucket index as an integer level.
The cumulative path state is:

```text
r[t] = sum_{u<=t} i[u]
```

Precompute prefix tables:

```text
C_-1_mse[t,r] = mean_n (prefix_value(r) - cumsum(y[n])[t])^2
```

Then:

```text
L_-1(path) = mean_t C_-1[t, r[t]].
```

The state size is roughly:

```text
R_t <= t * (K - 1) + 1
```

so exact DP is often feasible for `K ~= 11`, `H ~= 192`, especially per variable. If buckets are
not exactly uniform, either avoid inserting off-grid zero, use an epsilon grid aligned to zero, or
quantize prefix sums into prefix bins.

## 4. GPU Sampled Scoring Algorithm

Use this path when estimating top-k overlap, Pareto fronts, or nonlocal losses.

Inputs:

```text
idx: sampled bucket indices, shape (S, H), generated by Sobol/LHS/uniform
U0:  unary tables for 0-order losses
U1:  first-step unary tables for +1 losses
P1:  pairwise tables for +1 losses
C:   prefix tables for -1 losses
```

Scoring:

```text
score_0  = gather(U0[t, idx[:,t]]).sum_t
score_1  = gather(U1[0, idx[:,0]]) + gather(P1[t, idx[:,t-1], idx[:,t]]).sum_t
prefix   = cumsum(idx or centered_idx, dim=1)
score_m1 = gather(C[t, prefix[:,t]]).sum_t
```

GPU memory:

```text
idx tile:      B x H
scores tile:   B x M
lookup tables: H x K, H x K x K, H x R
```

Do not allocate `B x N x H`. If a metric seems to require it, first ask whether a lookup table,
moment formula, matrix multiplication, or sorted-CDF trick can remove `N`.

## 5. Exact Transfer-Matrix Moment Algorithm

Use this path to validate Monte Carlo correlations and to compute exact first/second moments for
local losses.

If features decompose as additive increments over path transitions:

```text
F_m(path) = sum_t phi_m(t, state_{t-1}, state_t)
```

maintain dynamic-programming arrays over current state:

```text
A[state]       = number / weight of paths ending in state
B[state,m]     = sum F_m over paths ending in state
C[state,m,l]   = sum F_m * F_l over paths ending in state
```

Transition update with increment `phi[m]`:

```text
A' += A
B'_m += B_m + A * phi_m
C'_{m,l} += C_{m,l} + phi_m * B_l + phi_l * B_m + A * phi_m * phi_l
```

At the end:

```text
E[F_m] = sum_state B[state,m] / sum_state A[state]
E[F_m F_l] = sum_state C[state,m,l] / sum_state A[state]
Cov = E[F_m F_l] - E[F_m]E[F_l]
Corr = Cov / sqrt(Var_m Var_l)
```

State choices:

```text
0/+1 only: state = last bucket index, size K
including -1: state = (last bucket index, prefix index), size K * R
```

Complexity:

```text
0/+1 exact moments: O(H * K^2 * M^2)
with prefix state:  O(H * K^2 * R * M^2) or optimized sparse transitions O(H * K * R * M^2)
```

This is the formal route for proving Monte Carlo correctness: compare sampled estimates with exact
transfer-matrix moments on feasible `H,K`, then use sample-doubling/bootstrap for large runs.

## 6. Pareto and Top-k at Scale

Top-k overlap is straightforward:

```text
score tile -> per-objective top-k heap or GPU topk -> merge heaps
```

Pareto is harder.

Recommended tiers:

1. **Two objectives**: sort by objective 1, scan running minimum of objective 2. Exact and fast.
2. **Three/four objectives, moderate S**: blockwise GPU dominance matrix:
   compare block `B x B x M`, reduce `all <= and any <`, update dominated mask.
3. **Large S or many objectives**: use epsilon Pareto archive:
   bin normalized objective space, keep best candidate per occupied epsilon cell.
4. **Research-grade implementation**: adapt parallel non-dominated sorting / GPU-BOS.

For this workflow, Pareto is used to choose candidate loss axes and weight regions, so an epsilon
archive is often enough during analysis. Exact NDS is only needed for final paper-quality plots.

## 7. Proposed Implementation Stack

Preferred production stack:

```text
PyTorch CUDA
torch.quasirandom.SobolEngine for QMC
torch.gather / advanced indexing for lookup scoring
torch.topk for per-objective top-k
blockwise CUDA/PyTorch dominance for Pareto
optional torch.compile after correctness is fixed
```

Fallback stack:

```text
NumPy/SciPy qmc for CPU prototypes
exact transfer matrix for small H/K validation
write output JSON compatible with the existing skill script
```

## 8. Implementation Milestones

Milestone 1: CPU table factorization

```text
precompute U0, U1, P1, C tables
score sampled paths using lookup tables
verify against naive S x N x H scoring on tiny data
```

Milestone 2: GPU sampled scoring

```text
generate Sobol/LHS indices in chunks
score 1e5-1e7 candidate paths per variable by gather/reduce
stream top-k and score moments without retaining all candidates
```

Milestone 3: exact transfer-matrix moments

```text
implement 0/+1 exact mean/cov
extend to prefix state for -1 on uniform epsilon grids
compare exact vs MC on H={4,7,12}, K={5,7,11}
```

Milestone 4: Pareto archive

```text
2D exact Pareto
blockwise 3D/4D dominance
epsilon archive for large S
hypervolume approximation
```

Milestone 5: ModernTSF integration

```text
tool/tsf.py landscape --config ... --samples ... --epsilon ...
write work_dirs/<dataset>/_landscape/<run_id>.json
produce heatmaps, selected losses, and suggested training config overrides
```

## 8.1 Current ModernTSF Implementation Status

Implemented scripts:

```text
scripts/table_factorized_landscape.py
  CPU NumPy prototype for local 0/+1/-1 table-factorized losses.

scripts/torch_table_factorized_landscape.py
  PyTorch CUDA implementation for large sampled scoring with Sobol/QMC candidates.

scripts/torch_loss_bank_landscape.py
  Expanded PyTorch CUDA implementation for broad loss-bank correlation analysis across
  -1, 0, +1, and freq(0) views.

scripts/loss_algorithm_graph.py
  Generates the machine-readable workflow DAG and stable feature index order used by
  the GPU loss-bank kernels and correlation matrices.
```

The GPU script includes:

```text
0:mse, 0:mae, 0:huber, 0:direction_loss
peak:weighted_mse
1:mse, 1:mae, 1:direction_loss
-1:mse
freq:low_mse, freq:high_mse       # FreDF-style frequency proxies
ema_trend:mse, ema_seasonal:mse   # DBLoss-style EMA decomposition proxies
```

The expanded loss-bank script currently scores 70 features:

```text
time-domain views:
  -1, 0, +1

per time-domain view, 20 metrics:
  mse, rmse, mae, pinball_q10, pinball_q50, pinball_q90,
  direction_loss, corr_loss, cosine_loss, mean_gap, std_gap, energy_gap,
  wasserstein_proxy, hist_kl, patch_mean_mse, patch_std_gap,
  haar_mse, lowpass_mse, highpass_mse, var_weighted_mse

frequency view, 10 metrics:
  full_mse, dc_mse, low_mse, high_mse,
  mag_full_mse, mag_low_mse, mag_high_mse,
  phase_cos_loss, centroid_gap, entropy_gap

total:
  3 * 20 + 10 = 70 loss features
```

The algorithm graph has 80 feature slots when advanced losses are included:

```text
70 implemented core features
10 advanced matrix-compute slots:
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

Generate it with:

```bash
python .agents/skills/multi-order-loss-landscape/scripts/loss_algorithm_graph.py \
  --include-advanced --out /tmp/loss_algorithm_graph.json
```

ETTh1 smoke result on this machine:

```text
environment: /root/.venvs/modernopt-cu124/bin/python
torch:       2.6.0+cu124
hardware:    8 x NVIDIA H20, ~98GB each
data:        ETTh1 train windows, N=8113, H=192, C=7
grid:        q05/q95, bucket_count=11 plus zero when inside range
sampling:    Sobol, per-variable

100k candidates x 7 variables: ~1.5 seconds on cuda:0
1M candidates x 7 variables:   ~7.7 seconds on cuda:0

100k vs 1M stability:
mean pairwise |delta corr| across variables: ~0.002
max pairwise |delta corr| across variables:  <0.018
selected combos unchanged for 5/7 variables; the other 2 only swapped near-tie orthogonal axes.
```

ETTh1 expanded loss-bank result:

```text
features:    70
correlation: 70 x 70 per variable
data:        ETTh1 train windows, N=8113, H=192, C=7

100k candidates x 7 variables: ~6.7 seconds on cuda:0
1M candidates x 7 variables:   ~16.1 seconds on cuda:0

100k vs 1M mean pairwise |delta corr|: ~0.004
selected combos unchanged for 5/7 variables; changed variables were near-tie swaps.
```

Interpretation:

```text
The GPU sampled table-factorized path runs end-to-end. The remaining research work is not
"can it run", but stronger validation: exact-small-H transfer matrix checks, multi-GPU sharding,
streaming Pareto archives for very large S, and training ablations using selected losses.
```

## 9. What to Prove in the Paper

The scalable algorithm supports three claims:

```text
1. Table factorization removes dependence on N during candidate scoring for common losses.
2. Transfer-matrix moments match exact enumeration while scaling polynomially in H,K for local
   losses, validating Monte Carlo/QMC estimates.
3. QMC/GPU sampled Pareto/top-k statistics select losses that outperform redundant or random
   auxiliary losses under stop-gradient normalized training.
```

The strongest experiment sequence:

```text
tiny exact enumeration
transfer-matrix exact moments
QMC sampled estimates
GPU large-H sampled estimates
training with selected losses
metric + visual + Pareto improvement
```

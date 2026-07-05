# Theory and Paper Notes: Multi-Order Orthogonal Loss Discovery

This reference supports method writing and agent reuse for a paper-style workflow:
estimate a variable-wise multi-order loss landscape from training data, select orthogonal loss
axes, and train with stop-gradient normalized multi-objective losses.

## Contents

1. Problem formulation
2. Variable-wise bucket space
3. Multi-order transforms
4. Loss landscape statistics
5. Approximation theory
6. Stop-gradient normalized optimization
7. Claims to prove experimentally
8. Suggested ablations and visualizations
9. Paper section skeleton

## 1. Problem Formulation

For each training window and variable, let the ground-truth forecast path be

```text
y = (y_1, ..., y_H) in R^H
```

and let a candidate forecast path be

```text
y_hat = (y_hat_1, ..., y_hat_H) in R^H.
```

The model always emits a 0-order path `y_hat`. Higher/lower order views are deterministic
operators applied after emission. This avoids changing the data loader or final metric space.

The goal is not to choose a loss by convention. The goal is to estimate, from the training set,
which loss axes are redundant, orthogonal, or conflicting, and then train on a small set of
representative objectives.

## 2. Variable-Wise Bucket Space

For each variable `c`, estimate robust support from the training set only:

```text
q_c^05 = Quantile_0.05(y_train[:, c])
q_c^95 = Quantile_0.95(y_train[:, c]).
```

Build a bucket grid with either a fixed bucket count `K_c` or precision `epsilon_c`:

```text
B_c = {q_c^05, q_c^05 + epsilon_c, ..., q_c^95}
K_c ~= (q_c^95 - q_c^05) / epsilon_c.
```

The finite candidate space is

```text
Omega_c = B_c^H.
```

Exact enumeration has size `|Omega_c| = K_c^H`, which is only practical for short horizons and
coarse buckets. Long-horizon analysis should estimate statistics over `Omega_c` using
Monte Carlo, Latin hypercube sampling, or randomized quasi-Monte Carlo.

## 3. Multi-Order Transforms

Define three views of the same emitted path:

```text
T_0(y_hat)    = y_hat
T_+1(y_hat)  = diff(anchor, y_hat)
T_-1(y_hat)  = cumsum(y_hat)
```

`anchor` is the last observed input value before the forecast horizon, so the first difference is
well defined:

```text
diff(anchor, y_hat)_1 = y_hat_1 - anchor
diff(anchor, y_hat)_t = y_hat_t - y_hat_{t-1}, t > 1.
```

Interpretation:

```text
-1 order: cumulative path / low-frequency drift / integral consistency
 0 order: point value / level / calibration in metric space
+1 order: local change / slope / high-frequency shape
```

Do not include `-1` by default. Cumulative losses can amplify early errors and should be added
only when the landscape and training evidence support them.

## 4. Loss Landscape Statistics

For order `r in {-1,0,+1}` and metric `m`, define

```text
L_{r,m}(y_hat, y) = ell_m(T_r(y_hat), T_r(y)).
```

For each candidate, collect the loss vector

```text
Phi(y_hat) = [L_1(y_hat), ..., L_M(y_hat)].
```

Estimate the following statistics over candidates:

```text
Correlation:       Corr(L_i, L_j)
Top-k overlap:     |Top_k(L_i) intersect Top_k(L_j)| / k
Pareto membership: nondominated candidates under selected losses
Hypervolume:       dominated volume against a reference point
Redundancy graph:  edges where |Corr| >= tau
```

Working rules:

```text
|Corr| >= 0.75: likely redundant axis
|Corr| <= 0.20: likely orthogonal axis
low top-k overlap: objectives select different candidate regions
Pareto contribution: objective changes the efficient frontier
```

## 5. Approximation Theory

The analysis has two approximation errors:

```text
total error = discretization error + sampling error.
```

### 5.1 Discretization Error

Let `Pi_epsilon(y_hat)` be the nearest bucket-grid projection of a continuous candidate path.
If a loss `L` is Lipschitz with constant `C_L` under a path norm, then

```text
|L(y_hat) - L(Pi_epsilon(y_hat))| <= C_L * ||y_hat - Pi_epsilon(y_hat)||.
```

For coordinate-wise bucket precision `epsilon`, under the infinity norm:

```text
||y_hat - Pi_epsilon(y_hat)||_inf <= epsilon / 2,
```

so

```text
|L(y_hat) - L(Pi_epsilon(y_hat))| = O(epsilon).
```

For transformed losses, the operator norm multiplies the constant:

```text
Lip(L o T_r) <= Lip(L) * ||T_r||.
```

For `+1` difference, `||T_+1||` is bounded by a small constant. For `-1` cumulative sum,
`||T_-1||` grows with horizon, which formally explains why cumsum losses can become unstable
for long horizons.

### 5.2 Monte Carlo Estimation Error

On the finite bucket space `Omega_c`, define the exact grid expectation:

```text
E_Omega[f] = (1 / |Omega_c|) sum_{y_hat in Omega_c} f(y_hat).
```

Monte Carlo estimates it with sampled candidates:

```text
E_n[f] = (1 / n) sum_{i=1}^n f(y_hat_i).
```

If robust clipping or normalization bounds `f in [0,1]`, Hoeffding's inequality gives

```text
P(|E_n[f] - E_Omega[f]| > eta) <= 2 exp(-2 n eta^2).
```

For `M` loss features and all pairwise statistics, a union bound gives sample complexity of the
form

```text
n = O(log(M^2 / delta) / eta^2),
```

for bounded moment estimates. The key point is that estimating the loss-relationship matrix scales
primarily with the number of loss features, not with the full enumeration size `K^H`.

For correlation, estimate bounded first and second moments. If each loss has variance bounded
away from zero, concentration of means, variances, and covariances implies concentration of the
sample correlation by continuous mapping. In practice, report bootstrap confidence intervals.

### 5.3 Quasi-Monte Carlo / Stratification

Uniform Monte Carlo is consistent but can waste samples in long horizons. Latin hypercube,
Sobol, Halton, or stratified quantile sampling reduce variance by spreading samples across each
time-coordinate marginal. This is important when the target statistic is a relationship between
losses rather than a rare-event tail probability.

Use exact enumeration on short horizons as a calibration test:

```text
small-H exact corr ~= sampled corr
small-H exact top-k overlap ~= sampled overlap
small-H exact selected axes == sampled selected axes
```

### 5.4 Stability Stopping Rule

Increase sample count until the landscape is stable:

```text
max |Corr_n - Corr_2n| < eta_corr
max |Overlap_n - Overlap_2n| < eta_overlap
selected loss axes unchanged
Pareto hypervolume relative change < eta_hv
```

Recommended starting tolerances:

```text
eta_corr = 0.03
eta_overlap = 0.05
eta_hv = 0.02
```

## 6. Stop-Gradient Normalized Optimization

Given selected losses `L_i`, train with

```text
scale_i = stopgrad(EMA(|L_i|))
L_total = sum_i w_i * L_i / scale_i.
```

This keeps objective magnitudes comparable while preserving each component's gradient direction.
It prevents a numerically large auxiliary loss from dominating merely due to scale.

Alternative batch-max form:

```text
balanced_i = L_i / stopgrad(|L_i|) * stopgrad(max_j |L_j|)
L_total = sum_i w_i * balanced_i.
```

Use EMA for longer training runs because batch-max normalization can be noisy.

## 7. Claims to Prove Experimentally

Main method claim:

```text
Multi-order loss-landscape analysis predicts which losses are complementary. Losses selected
from stable orthogonal axes produce better Pareto tradeoffs than single losses or redundant
loss combinations.
```

Evidence required:

```text
1. Exact-vs-sampled validation on small H.
2. Sampling stability as n increases.
3. Orthogonal selected losses outperform redundant selected losses.
4. Pareto-selected configurations improve hypervolume.
5. Final target-space metrics improve or maintain primary performance.
6. Visualizations show better path behavior in the selected order spaces.
```

## 8. Suggested Ablations and Visualizations

Baselines:

```text
single main loss
redundant auxiliary loss, e.g. MSE + RMSE
random auxiliary loss
orthogonal selected loss
Pareto-selected weighted loss
```

Common candidate families:

```text
0:MSE
0:MAE
0:MSE + +1:MSE
0:MAE + +1:MAE
0:MSE + 0:std_gap
0:IC + 0:std_gap
0:IC + +1:direction_loss
0:MSE + weak(-1:MSE) + +1:MSE
```

Visualizations:

```text
0-order prediction vs ground truth
+1-order diff(pred) vs diff(gt)
-1-order cumsum(pred) vs cumsum(gt)
prediction std / target std
loss correlation heatmap
top-k overlap heatmap
Pareto scatter/front
hypervolume across configurations
case studies where single loss fails but selected multi-loss improves
```

## 9. Paper Section Skeleton

Suggested title:

```text
Multi-Order Orthogonal Loss Discovery for Long-Term Time-Series Forecasting
```

Suggested contributions:

```text
1. A variable-wise multi-order loss landscape for time-series forecasting.
2. A finite-grid plus Monte Carlo theory for estimating loss orthogonality with controlled error.
3. A stop-gradient normalized multi-objective training rule for selected loss axes.
4. Empirical evidence that orthogonal loss combinations improve metrics and path visual quality.
```

Suggested method sections:

```text
3.1 Variable-wise bucketized candidate space
3.2 Multi-order transforms: -1, 0, +1
3.3 Loss landscape statistics: correlation, overlap, Pareto
3.4 Monte Carlo approximation and stability
3.5 Stop-gradient normalized multi-objective training
```

Suggested experiments:

```text
E1 Exact enumeration vs Monte Carlo on small horizons.
E2 Landscape stability across sample sizes and seeds.
E3 Loss-axis clustering across datasets/variables.
E4 Training comparison: single, redundant, random, orthogonal, Pareto.
E5 Visualization of 0/+1/-1 order behavior.
E6 Low-SNR return case: MSE collapse, IC/std-gap auxiliary objectives.
```

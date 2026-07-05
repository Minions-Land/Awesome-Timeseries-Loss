# Time-Series Loss Catalog for Loss-Landscape Analysis

Use this catalog to decide which loss families should be included in the multi-order loss
landscape. The goal is not to train all losses blindly. The goal is to map each proposed loss to a
computational family so the scalable landscape engine can estimate whether it is redundant,
orthogonal, or conflicting with existing objectives.

For paper writing, prefer citing the primary paper or official repository listed here. Re-check
publication status before final submission.

## 1. Baseline Distance and Calibration Losses

### MSE / MAE / RMSE / Huber

Role:

```text
point-wise calibration and scale fidelity in 0-order space
```

Landscape family:

```text
unary table factorization
U[t,k] = mean_n ell(b[k], y[n,t])
```

Notes:

```text
MSE, MAE, and RMSE are usually highly redundant.
Huber can be included when outliers or peaks are important.
```

## 2. Multi-Order Path Losses

### Difference / Slope Loss

Role:

```text
+1-order local dynamics, slope, high-frequency shape
```

Landscape family:

```text
pairwise transition tables
P[t,k_prev,k_cur] = mean_n ell(b[k_cur]-b[k_prev], y[n,t]-y[n,t-1])
```

Notes:

```text
This is the simplest scalable loss beyond point-wise MSE.
It was the strongest positive result in the ETTh1 log-return/difference experiments.
```

### Cumsum / Integral Loss

Role:

```text
-1-order path drift, low-frequency consistency, accumulated bias
```

Landscape family:

```text
prefix-state tables or sampled prefix cumsum gather
```

Notes:

```text
Do not include by default. Operator norm grows with horizon and can amplify early errors.
Use weak weights or require landscape evidence before training.
```

## 3. Frequency and Transform Alignment Losses

### FreDF / Frequency-Domain Direct Forecast

Primary source:

```text
Wang et al., "FreDF: Learning to Forecast in the Frequency Domain" / "Label Correlation
Biases Direct Time Series Forecast", ICLR 2025.
https://arxiv.org/html/2402.02399v2
https://github.com/Master-PLC/FreDF
```

Core idea:

```text
Direct multi-step forecasting treats future labels as independent tasks despite label
autocorrelation. FreDF aligns predictions and labels in the FFT domain to reduce label
autocorrelation bias.
```

Canonical loss axis:

```text
frequency MAE / L1 on FFT coefficients, optionally fused with temporal loss
L = L_time + lambda * ||FFT(y_hat) - FFT(y)||_1
```

Landscape family:

```text
linear orthogonal transform loss
sampled GPU scoring: FFT over candidate paths, then compare to precomputed label FFT moments
exact DP: difficult for L1 FFT because FFT is global over horizon
moment factorization: possible for squared frequency loss because FFT is linear/orthogonal
```

Include as:

```text
freq:l1
freq:mse
freq:low_band
freq:high_band
phase/amplitude split if needed
```

### Time-o1 / TransDF: Transformed Label Alignment

Primary source:

```text
Wang et al., "TransDF: Time-Series Forecasting Needs Transformed Label Alignment" /
"Time-o1: Time-Series Forecasting Needs Transformed Label Alignment", 2025.
https://arxiv.org/abs/2505.17847
https://github.com/Master-PLC/Time-o1
```

Core idea:

```text
Transform the label sequence into decorrelated components with discriminated significance, then
align the most significant components to reduce autocorrelation bias and task count.
```

Landscape family:

```text
linear transform + component selection
similar to FreDF but transform basis may be learned/data-dependent or chosen by significance
```

Include as:

```text
transform:top_components_mse
transform:top_components_mae
transform:component_weighted
```

### QDF: Quadratic Direct Forecast

Primary source:

```text
Wang et al., "Quadratic Direct Forecast for Training Multi-Step Time-Series Forecast Models",
2025.
https://arxiv.org/abs/2511.00053
https://github.com/Master-PLC/QDF
```

Core idea:

```text
Use a quadratic-form weighted objective where off-diagonal weights model label autocorrelation
and non-uniform diagonal weights model heterogeneous horizon-step importance.
```

Canonical loss axis:

```text
e = y_hat - y
L_qdf = e^T W e
```

Landscape family:

```text
quadratic global path loss
sampled scoring: matrix-vector multiply per candidate path
moment factorization: exact mean/cov possible if W fixed and using bucket path moments
```

Include as:

```text
quad:fixed_cov_weighted
quad:adaptive_qdf_proxy
```

## 4. Decomposition and Structural Losses

### DBLoss: Decomposition-Based Loss

Primary source:

```text
Qiu et al., "DBLoss: Decomposition-based Loss Function for Time Series Forecasting",
NeurIPS 2025 / arXiv 2025.
https://arxiv.org/html/2510.23672v1
https://github.com/decisionintelligence/DBLoss
```

Core idea:

```text
Decompose prediction and ground truth inside the forecasting horizon into trend and seasonal
components using EMA, compute separate losses, and combine them with stop-gradient scale
alignment.
```

Important connection:

```text
DBLoss independently supports the same stop-gradient normalization principle we want for
multi-objective loss balancing.
```

Landscape family:

```text
linear recursive filter / EMA transform
sampled scoring: apply EMA filter to candidate paths
table factorization: possible as a linear transform for squared losses; L1 needs sampled scoring
```

Include as:

```text
ema_trend:mse
ema_seasonal:mse
ema_trend:mae
ema_seasonal:mae
dbloss:aligned
```

### PSLoss: Patch-wise Structural Loss

Primary source:

```text
Kudrat et al., "Patch-wise Structural Loss for Time Series Forecasting", 2025.
https://arxiv.org/abs/2503.00877
```

Core idea:

```text
Compare prediction and label at the patch level using local statistics such as correlation,
variance, and mean, then combine with point-wise loss.
```

Landscape family:

```text
patch/window local statistics
sampled scoring: sliding patch reductions over candidate paths
table factorization: patch mean/variance can be factorized partly; patch correlation needs
candidate patch moments and label moments
```

Include as:

```text
patch:mean_gap
patch:var_gap
patch:corr_loss
patch:structural
```

### CP Loss: Channel-wise Perceptual Loss

Primary source:

```text
Zha et al., "CP Loss: Channel-wise Perceptual Loss for Time Series Forecasting", 2026.
https://arxiv.org/abs/2601.18829
https://github.com/zyh16143998882/CP_Loss
```

Core idea:

```text
Learn a unique channel-wise perceptual space using channel-wise filters, then compute losses in
that learned multi-scale perceptual representation.
```

Landscape family:

```text
learned channel-wise filter bank / convolutional transform
sampled GPU scoring: apply fixed or learned filters to candidate paths
exact DP: not recommended unless filters are local and loss decomposes additively
```

Include as:

```text
channel_filter:low_scale
channel_filter:high_scale
perceptual:multi_scale_mse
```

## 5. Alignment / Shape-Aware Losses

### Soft-DTW

Primary source:

```text
Cuturi and Blondel, "Soft-DTW: a Differentiable Loss Function for Time-Series", ICML 2017.
https://arxiv.org/abs/1703.01541
```

Core idea:

```text
Smooth the dynamic-time-warping minimum over alignment paths to obtain a differentiable
time-warping loss.
```

Landscape family:

```text
alignment dynamic programming, O(H^2) per candidate/label pair
large-scale landscape: use prototypes, downsampled horizons, lower bounds, or patch-level
approximations; avoid full samples x windows x H^2 scoring
```

Include as:

```text
align:soft_dtw_proxy
align:downsampled_soft_dtw
```

### DILATE

Primary source:

```text
Le Guen and Thome, "Shape and Time Distortion Loss for Training Deep Time Series Forecasting
Models", NeurIPS 2019.
https://arxiv.org/abs/1909.09020
```

Core idea:

```text
Combine a shape term and a temporal distortion term so forecasts capture both waveform shape and
event timing.
```

Landscape family:

```text
alignment dynamic programming with shape/time components
best used as a sampled/prototype loss axis rather than exhaustive table-factorized axis
```

Include as:

```text
align:dilate_shape
align:dilate_time
align:dilate_total
```

### TILDE-Q

Primary source:

```text
Lee et al., "TILDE-Q: A Transformation Invariant Loss Function for Time-Series Forecasting",
ICLR 2023.
https://arxiv.org/abs/2210.15050
https://github.com/HyunWookL/TILDE-Q
```

Core idea:

```text
A compact shape-aware loss designed to be invariant to amplitude and phase distortions while
capturing periodic and non-periodic temporal dynamics.
```

Landscape family:

```text
shape / transform-invariant loss
implementation-specific; usually sampled scoring, not local transfer-matrix factorization
```

Include as:

```text
shape:tilde_q
```

## 6. Distributional and Optimal-Transport Losses

### DistDF: Joint-Distribution Wasserstein Alignment

Primary source:

```text
Wang et al., "DistDF: Time-Series Forecasting Needs Joint-Distribution Wasserstein Alignment",
ICLR 2026 / arXiv 2025.
https://arxiv.org/abs/2510.24574
https://github.com/Master-PLC/DistDF
```

Core idea:

```text
Align forecast and label distributions with a joint-distribution Wasserstein discrepancy that
upper bounds the conditional discrepancy of interest and is differentiably estimable.
```

Landscape family:

```text
distribution / optimal transport
sampled scoring over batches of candidate paths; exact per-path unary factorization usually not
available because the loss is distribution-level
```

Include as:

```text
dist:wasserstein_path
dist:joint_wasserstein_proxy
dist:sinkhorn
```

### Quantile / Pinball / CRPS / Gaussian NLL

Role:

```text
probabilistic calibration, uncertainty width, coverage
```

Landscape family:

```text
requires distributional forecast candidates, not only point path candidates
```

Notes:

```text
Use the probabilistic-forecasting skill for model integration. In this landscape skill, include
these only when candidate objects contain quantiles or distribution parameters.
```

## 7. Peak / Event-Focused Losses

### Enhanced Peak Loss / Peak-Weighted Objectives

Primary source:

```text
Somehsaraie et al., "A New Loss Function for Enhancing Peak Prediction in Time Series Data with
High Variability", Forecasting 2025.
https://www.mdpi.com/2571-9394/7/4/75
```

Core idea:

```text
Increase penalty for errors around peak/extreme regions, often with thresholded or adaptive
weights.
```

Landscape family:

```text
weighted unary table if peak labels are determined from y
pairwise or patch table if peaks are defined by local shape
```

Include as:

```text
peak:weighted_mse
peak:weighted_mae
peak:under_prediction_penalty
```

## 8. Mapping Losses to Scalable Compute Families

Use this map when implementing GPU algorithms:

```text
unary table:
  MSE, MAE, Huber, peak-weighted point losses, 0-order direction

pairwise transition table:
  +1 diff MSE/MAE/direction, local slope penalties

prefix-state table:
  -1 cumsum MSE/MAE proxies

linear transform:
  FreDF FFT MSE/L1, Time-o1/TransDF component alignment, QDF if W fixed

recursive/convolutional filter:
  DBLoss EMA trend/seasonal, CP Loss fixed filters, wavelet/multiscale perceptual losses

patch statistics:
  PSLoss patch mean/variance/correlation

alignment dynamic programming:
  Soft-DTW, DILATE, TILDE-Q-like alignment/shape losses

distributional/OT:
  DistDF, Wasserstein, Sinkhorn, CRPS/quantile when candidates are distributions
```

## 9. How to Add a New Loss to the Workflow

For each new loss, add a record with:

```text
name
primary source URL
mathematical form
transform/order space
decomposability: unary | pairwise | prefix | linear | filter | patch | DP | OT
GPU scoring plan
exact-moment feasibility
training-loss differentiability
expected failure modes
```

Decision rule:

```text
If a loss cannot be scored at landscape scale, implement a proxy first.
If a proxy is selected as orthogonal and useful, then implement the full training loss.
```

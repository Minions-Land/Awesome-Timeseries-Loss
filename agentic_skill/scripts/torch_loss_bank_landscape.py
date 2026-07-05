#!/usr/bin/env python
"""Expanded GPU loss-bank landscape sampler.

This script implements the larger problem definition:

1. sample candidate paths in 0-order space;
2. map every sampled path to -1, 0, +1, and frequency views;
3. score a broad loss bank in each view;
4. estimate the full pairwise loss-correlation matrix on GPU.

It avoids samples x windows x horizon tensors. For each variable and view it
precomputes label moments, sorted CDF tables, histogram references, patch
statistics, and fixed-filter statistics. Candidate chunks are then scored as
chunk x horizon tensors.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from loss_registry import load_loss_registry, metric_names, preference

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "torch_loss_bank_landscape.py requires PyTorch. Use "
        "/root/.venvs/modernopt-cu124/bin/python on this machine. "
        f"Import error: {type(exc).__name__}: {exc}"
    )


DEFAULT_TIME_SPACES = ["-1", "0", "1"]
SPACE_METRICS = [
    "mse",
    "rmse",
    "mae",
    "pinball_q10",
    "pinball_q50",
    "pinball_q90",
    "direction_loss",
    "corr_loss",
    "cosine_loss",
    "mean_gap",
    "std_gap",
    "energy_gap",
    "wasserstein_proxy",
    "hist_kl",
    "patch_mean_mse",
    "patch_std_gap",
    "haar_mse",
    "lowpass_mse",
    "highpass_mse",
    "var_weighted_mse",
]
FREQ_METRICS = [
    "full_mse",
    "dc_mse",
    "low_mse",
    "high_mse",
    "mag_full_mse",
    "mag_low_mse",
    "mag_high_mse",
    "phase_cos_loss",
    "centroid_gap",
    "entropy_gap",
]

PREFERENCE = [
    "0:mse",
    "1:mse",
    "freq:low_mse",
    "freq:mag_low_mse",
    "0:corr_loss",
    "1:corr_loss",
    "0:std_gap",
    "1:direction_loss",
    "0:direction_loss",
    "-1:mse",
]


def load_arrays(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    data = np.load(str(args.npz), allow_pickle=True)
    y = np.asarray(data[args.y_key], dtype=np.float32)
    if y.ndim != 3:
        raise ValueError("y must have shape (num_windows, pred_len, num_variables)")
    if args.anchor_key and args.anchor_key in data:
        anchor = np.asarray(data[args.anchor_key], dtype=np.float32)
    else:
        anchor = np.zeros((y.shape[0], y.shape[2]), dtype=np.float32)
    if anchor.shape != (y.shape[0], y.shape[2]):
        raise ValueError("anchor must have shape (num_windows, num_variables)")
    if args.columns_key and args.columns_key in data:
        columns = [str(x) for x in data[args.columns_key].tolist()]
    else:
        columns = [str(i) for i in range(y.shape[2])]
    return y, anchor, columns


def make_buckets(
    values: np.ndarray,
    bucket_count: int,
    epsilon: float | None,
    max_bucket_count: int,
    q_low: float,
    q_high: float,
    include_zero: bool,
) -> Tuple[np.ndarray, float, float]:
    lo = float(np.quantile(values, q_low))
    hi = float(np.quantile(values, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        center = float(np.nanmedian(values))
        if not np.isfinite(center):
            center = 0.0
        lo, hi = center - 1.0, center + 1.0
    if epsilon is not None and epsilon > 0:
        count = int(math.ceil((hi - lo) / epsilon)) + 1
        count = max(2, min(int(max_bucket_count), count))
    else:
        count = int(bucket_count)
    buckets = np.linspace(lo, hi, count, dtype=np.float32)
    if include_zero and lo <= 0.0 <= hi and not np.any(np.isclose(buckets, 0.0)):
        buckets = np.sort(np.unique(np.concatenate([buckets, np.array([0.0], dtype=np.float32)])))
    return buckets.astype(np.float32), lo, hi


def diff_with_anchor(y: torch.Tensor, anchor: torch.Tensor | float) -> torch.Tensor:
    out = torch.empty_like(y)
    if isinstance(anchor, torch.Tensor):
        out[:, 0] = y[:, 0] - anchor
    else:
        out[:, 0] = y[:, 0] - float(anchor)
    out[:, 1:] = y[:, 1:] - y[:, :-1]
    return out


def apply_order(y: torch.Tensor, order: int, anchor: torch.Tensor | float | None = None) -> torch.Tensor:
    if order == 0:
        return y
    if order < 0:
        out = y
        for _ in range(abs(order)):
            out = torch.cumsum(out, dim=1)
        return out
    out = y
    cur_anchor: torch.Tensor | float = 0.0 if anchor is None else anchor
    for _ in range(order):
        out = diff_with_anchor(out, cur_anchor)
        cur_anchor = 0.0
    return out


def ema_filter(x: torch.Tensor, alpha: float) -> torch.Tensor:
    parts = [x[:, 0]]
    prev = parts[0]
    a = float(alpha)
    for t in range(1, x.shape[1]):
        prev = a * x[:, t] + (1.0 - a) * prev
        parts.append(prev)
    return torch.stack(parts, dim=1)


def haar_transform(x: torch.Tensor) -> torch.Tensor:
    usable = (x.shape[1] // 2) * 2
    if usable == 0:
        return x
    even = x[:, :usable]
    avg = 0.5 * (even[:, 0::2] + even[:, 1::2])
    detail = 0.5 * (even[:, 0::2] - even[:, 1::2])
    return torch.cat([avg, detail], dim=1)


def normalized_centered(x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean(dim=1, keepdim=True)
    denom = centered.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    return centered / denom


def normalized(x: torch.Tensor) -> torch.Tensor:
    denom = x.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    return x / denom


def per_path_std(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=1, keepdim=True)).pow(2).mean(dim=1).sqrt()


def patch_view(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    usable = (x.shape[1] // patch_size) * patch_size
    if usable == 0:
        return x[:, :1].unsqueeze(1)
    return x[:, :usable].reshape(x.shape[0], usable // patch_size, patch_size)


@dataclass
class SpaceStats:
    labels: torch.Tensor
    mean_t: torch.Tensor
    sq_mean_t: torch.Tensor
    sorted_t: torch.Tensor
    prefix_t: torch.Tensor
    pos_frac_t: torch.Tensor
    neg_frac_t: torch.Tensor
    zero_frac_t: torch.Tensor
    label_unit_center_mean: torch.Tensor
    label_unit_mean: torch.Tensor
    path_mean_mean: torch.Tensor
    path_std_mean: torch.Tensor
    path_energy_mean: torch.Tensor
    sorted_path_mean: torch.Tensor
    hist_prob: torch.Tensor
    hist_bins: torch.Tensor
    patch_mean_mean: torch.Tensor
    patch_mean_sq_mean: torch.Tensor
    patch_std_mean: torch.Tensor
    haar_mean: torch.Tensor
    haar_sq_mean: torch.Tensor
    low_mean: torch.Tensor
    low_sq_mean: torch.Tensor
    high_mean: torch.Tensor
    high_sq_mean: torch.Tensor
    var_weight: torch.Tensor


@dataclass
class FreqStats:
    fft_mean: torch.Tensor
    fft_abs2_mean: torch.Tensor
    mag_mean: torch.Tensor
    mag_sq_mean: torch.Tensor
    phase_unit_mean: torch.Tensor
    low_mask: torch.Tensor
    high_mask: torch.Tensor
    dc_mask: torch.Tensor
    freq_index: torch.Tensor
    centroid_mean: torch.Tensor
    entropy_mean: torch.Tensor


@dataclass
class AdvancedStats:
    label_mean: torch.Tensor
    components: torch.Tensor
    component_weight: torch.Tensor
    proj_mean: torch.Tensor
    proj_sq_mean: torch.Tensor
    top_sorted: torch.Tensor
    top_prefix: torch.Tensor
    label_embedding_mean: torch.Tensor
    label_embedding_sq_mean: torch.Tensor
    label_embedding_unit_mean: torch.Tensor
    prototypes: torch.Tensor
    prototype_peaks: torch.Tensor
    projection_vectors: torch.Tensor
    projection_sorted: torch.Tensor
    projection_prefix: torch.Tensor


def is_int_space(value: str) -> bool:
    try:
        int(value)
        return True
    except Exception:
        return False


def downsample_path(x: torch.Tensor, max_len: int) -> torch.Tensor:
    if x.shape[1] <= max_len:
        return x
    return F.interpolate(x.unsqueeze(1), size=int(max_len), mode="linear", align_corners=False).squeeze(1)


def cp_embedding(x: torch.Tensor, alpha: float) -> torch.Tensor:
    d1 = diff_with_anchor(x, 0.0)
    d2 = diff_with_anchor(d1, 0.0)
    low = ema_filter(x, alpha)
    high = x - low
    return torch.cat([x, d1, d2, low, high], dim=1)


def expected_abs_1d(z: torch.Tensor, sorted_values: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    z = z.contiguous()
    idx = torch.searchsorted(sorted_values, z, right=True).clamp(0, sorted_values.shape[0])
    left_sum = prefix[idx]
    total_sum = prefix[-1]
    n = float(sorted_values.shape[0])
    idx_f = idx.to(z.dtype)
    right_count = n - idx_f
    abs_sum = z * idx_f - left_sum + (total_sum - left_sum) - z * right_count
    return abs_sum / n


def expected_abs_projections(z: torch.Tensor, sorted_values: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
    rows = []
    for r in range(z.shape[1]):
        rows.append(expected_abs_1d(z[:, r], sorted_values[r], prefix[r]))
    return torch.stack(rows, dim=1)


def softmin(values: torch.Tensor, tau: float, dim: int = 1) -> torch.Tensor:
    t = max(float(tau), 1e-6)
    return -t * torch.logsumexp(-values / t, dim=dim)


def batched_soft_dtw(x: torch.Tensor, proto: torch.Tensor, gamma: float) -> torch.Tensor:
    # x: B x L, proto: P x L, returns B x P soft-DTW scores.
    b, l = x.shape
    p = proto.shape[0]
    g = max(float(gamma), 1e-6)
    cost = (x[:, None, :, None] - proto[None, :, None, :]).pow(2)
    inf = torch.full((b, p), float("inf"), device=x.device, dtype=x.dtype)
    prev_rows = [torch.full((b, p, l + 1), float("inf"), device=x.device, dtype=x.dtype) for _ in range(l + 1)]
    prev_rows[0][:, :, 0] = 0.0
    for i in range(1, l + 1):
        row = torch.full((b, p, l + 1), float("inf"), device=x.device, dtype=x.dtype)
        for j in range(1, l + 1):
            choices = torch.stack([prev_rows[i - 1][:, :, j], row[:, :, j - 1], prev_rows[i - 1][:, :, j - 1]], dim=0)
            soft_prev = -g * torch.logsumexp(-choices / g, dim=0)
            row[:, :, j] = cost[:, :, i - 1, j - 1] + soft_prev
        prev_rows[i] = row
    out = prev_rows[l][:, :, l]
    return torch.where(torch.isfinite(out), out, inf)


def build_advanced_stats(y0: torch.Tensor, args: argparse.Namespace) -> AdvancedStats:
    n, h = y0.shape
    mean = y0.mean(dim=0)
    centered = y0 - mean.view(1, -1)
    rank = max(1, min(int(args.advanced_rank), h))
    cov = centered.transpose(0, 1).matmul(centered) / max(1, n)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)[:rank]
    components = evecs[:, order].contiguous()
    weights = evals[order].clamp_min(0.0)
    weights = weights / weights.sum().clamp_min(1e-12)
    proj = centered.matmul(components)
    top_sorted = torch.sort(proj[:, 0]).values.contiguous()
    top_prefix = torch.cat([torch.zeros(1, device=y0.device, dtype=y0.dtype), torch.cumsum(top_sorted, dim=0)])

    emb = cp_embedding(y0, args.ema_alpha)
    emb_unit = normalized_centered(emb)

    proto_count = max(1, min(int(args.advanced_prototypes), n))
    proto_idx = torch.linspace(0, n - 1, proto_count, device=y0.device).round().long()
    proto = downsample_path(y0[proto_idx], int(args.advanced_align_len)).contiguous()
    proto_peaks = torch.argmax(proto.abs(), dim=1).to(y0.dtype)

    proj_count = max(1, int(args.advanced_projections))
    gen = torch.Generator(device=y0.device)
    gen.manual_seed(int(args.seed) + 7919)
    vectors = torch.randn((proj_count, h), device=y0.device, dtype=y0.dtype, generator=gen)
    vectors = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-12)
    label_proj = y0.matmul(vectors.transpose(0, 1)).transpose(0, 1).contiguous()
    projection_sorted = torch.sort(label_proj, dim=1).values.contiguous()
    projection_prefix = torch.cat(
        [torch.zeros((proj_count, 1), device=y0.device, dtype=y0.dtype), torch.cumsum(projection_sorted, dim=1)],
        dim=1,
    ).contiguous()

    return AdvancedStats(
        label_mean=mean.contiguous(),
        components=components,
        component_weight=weights.contiguous(),
        proj_mean=proj.mean(dim=0).contiguous(),
        proj_sq_mean=proj.pow(2).mean(dim=0).contiguous(),
        top_sorted=top_sorted,
        top_prefix=top_prefix,
        label_embedding_mean=emb.mean(dim=0).contiguous(),
        label_embedding_sq_mean=emb.pow(2).mean(dim=0).contiguous(),
        label_embedding_unit_mean=emb_unit.mean(dim=0).contiguous(),
        prototypes=proto,
        prototype_peaks=proto_peaks,
        projection_vectors=vectors,
        projection_sorted=projection_sorted,
        projection_prefix=projection_prefix,
    )


def build_space_stats(labels: torch.Tensor, args: argparse.Namespace) -> SpaceStats:
    n, h = labels.shape
    labels_t = labels.transpose(0, 1).contiguous()
    sorted_t = torch.sort(labels_t, dim=1).values.contiguous()
    prefix_t = torch.cat(
        [torch.zeros((h, 1), device=labels.device, dtype=labels.dtype), torch.cumsum(sorted_t, dim=1)],
        dim=1,
    ).contiguous()
    centered = labels - labels.mean(dim=1, keepdim=True)
    label_unit_center_mean = normalized_centered(labels).mean(dim=0)
    label_unit_mean = normalized(labels).mean(dim=0)
    path_std = centered.pow(2).mean(dim=1).sqrt()
    path_energy = labels.pow(2).mean(dim=1).sqrt()
    bins = torch.linspace(
        float(torch.quantile(labels.reshape(-1), args.hist_q_low)),
        float(torch.quantile(labels.reshape(-1), args.hist_q_high)),
        int(args.hist_bins) + 1,
        device=labels.device,
        dtype=labels.dtype,
    )
    if torch.isclose(bins[0], bins[-1]):
        bins = torch.linspace(-1.0, 1.0, int(args.hist_bins) + 1, device=labels.device, dtype=labels.dtype)
    ids = torch.bucketize(labels, bins[1:-1])
    hist = torch.stack([(ids == i).float().mean() for i in range(int(args.hist_bins))])
    hist = (hist + 1e-8) / (hist.sum() + 1e-8 * hist.numel())

    patches = patch_view(labels, int(args.patch_size))
    patch_mean = patches.mean(dim=2)
    patch_std = (patches - patch_mean.unsqueeze(2)).pow(2).mean(dim=2).sqrt()
    haar = haar_transform(labels)
    low = ema_filter(labels, args.ema_alpha)
    high = labels - low
    var_t = labels.var(dim=0, unbiased=False)
    var_weight = var_t / var_t.mean().clamp_min(1e-12)
    return SpaceStats(
        labels=labels,
        mean_t=labels.mean(dim=0).contiguous(),
        sq_mean_t=labels.pow(2).mean(dim=0).contiguous(),
        sorted_t=sorted_t,
        prefix_t=prefix_t,
        pos_frac_t=(labels > 0).float().mean(dim=0).contiguous(),
        neg_frac_t=(labels < 0).float().mean(dim=0).contiguous(),
        zero_frac_t=(labels == 0).float().mean(dim=0).contiguous(),
        label_unit_center_mean=label_unit_center_mean.contiguous(),
        label_unit_mean=label_unit_mean.contiguous(),
        path_mean_mean=labels.mean(dim=1).mean(),
        path_std_mean=path_std.mean(),
        path_energy_mean=path_energy.mean(),
        sorted_path_mean=torch.sort(labels, dim=1).values.mean(dim=0).contiguous(),
        hist_prob=hist.contiguous(),
        hist_bins=bins.contiguous(),
        patch_mean_mean=patch_mean.mean(dim=0).contiguous(),
        patch_mean_sq_mean=patch_mean.pow(2).mean(dim=0).contiguous(),
        patch_std_mean=patch_std.mean(dim=0).contiguous(),
        haar_mean=haar.mean(dim=0).contiguous(),
        haar_sq_mean=haar.pow(2).mean(dim=0).contiguous(),
        low_mean=low.mean(dim=0).contiguous(),
        low_sq_mean=low.pow(2).mean(dim=0).contiguous(),
        high_mean=high.mean(dim=0).contiguous(),
        high_sq_mean=high.pow(2).mean(dim=0).contiguous(),
        var_weight=var_weight.contiguous(),
    )


def build_freq_stats(y0: torch.Tensor, args: argparse.Namespace) -> FreqStats:
    fft = torch.fft.rfft(y0, dim=1, norm="ortho")
    mag = fft.abs()
    f = fft.shape[1]
    low_count = max(1, int(round(max(1, f - 1) * float(args.freq_low_frac))))
    high_count = max(1, int(round(max(1, f - 1) * float(args.freq_high_frac))))
    low = torch.zeros(f, device=y0.device, dtype=torch.bool)
    high = torch.zeros(f, device=y0.device, dtype=torch.bool)
    dc = torch.zeros(f, device=y0.device, dtype=torch.bool)
    dc[0] = True
    if f <= 2:
        low[:] = True
    else:
        low[1 : min(f, 1 + low_count)] = True
    high[max(0, f - high_count) : f] = True
    phase_unit = fft / mag.clamp_min(1e-12)
    power = mag.pow(2)
    prob = power / power.sum(dim=1, keepdim=True).clamp_min(1e-12)
    freq_index = torch.arange(f, device=y0.device, dtype=y0.dtype)
    centroid = (prob * freq_index.view(1, -1)).sum(dim=1) / max(1, f - 1)
    entropy = -(prob * (prob + 1e-12).log()).sum(dim=1) / math.log(max(2, f))
    return FreqStats(
        fft_mean=fft.mean(dim=0).contiguous(),
        fft_abs2_mean=fft.abs().pow(2).mean(dim=0).contiguous(),
        mag_mean=mag.mean(dim=0).contiguous(),
        mag_sq_mean=mag.pow(2).mean(dim=0).contiguous(),
        phase_unit_mean=phase_unit.mean(dim=0).contiguous(),
        low_mask=low,
        high_mask=high,
        dc_mask=dc,
        freq_index=freq_index,
        centroid_mean=centroid.mean(),
        entropy_mean=entropy.mean(),
    )


def expected_abs(z: torch.Tensor, stats: SpaceStats) -> torch.Tensor:
    # Returns E_n |z_t - y_{n,t}| for every sample and time.
    z_t = z.transpose(0, 1).contiguous()
    idx = torch.searchsorted(stats.sorted_t, z_t, right=True).clamp(0, stats.sorted_t.shape[1])
    left_sum = torch.gather(stats.prefix_t, 1, idx)
    total_sum = stats.prefix_t[:, -1:].expand_as(left_sum)
    n = float(stats.sorted_t.shape[1])
    idx_f = idx.to(z.dtype)
    right_count = n - idx_f
    abs_sum = z_t * idx_f - left_sum + (total_sum - left_sum) - z_t * right_count
    return (abs_sum / n).transpose(0, 1).contiguous()


def expected_pinball(z: torch.Tensor, stats: SpaceStats, q: float) -> torch.Tensor:
    z_t = z.transpose(0, 1).contiguous()
    idx = torch.searchsorted(stats.sorted_t, z_t, right=True).clamp(0, stats.sorted_t.shape[1])
    left_sum = torch.gather(stats.prefix_t, 1, idx)
    total_sum = stats.prefix_t[:, -1:].expand_as(left_sum)
    n = float(stats.sorted_t.shape[1])
    idx_f = idx.to(z.dtype)
    right_count = n - idx_f
    under = total_sum - left_sum - z_t * right_count  # y - z, y > z
    over = z_t * idx_f - left_sum  # z - y, y <= z
    loss = float(q) * under + (1.0 - float(q)) * over
    return (loss / n).transpose(0, 1).contiguous()


def point_mse_by_time(z: torch.Tensor, stats: SpaceStats) -> torch.Tensor:
    return z.pow(2) - 2.0 * z * stats.mean_t.view(1, -1) + stats.sq_mean_t.view(1, -1)


def hist_kl(z: torch.Tensor, stats: SpaceStats) -> torch.Tensor:
    ids = torch.bucketize(z, stats.hist_bins[1:-1])
    probs = []
    for i in range(stats.hist_prob.numel()):
        probs.append((ids == i).float().mean(dim=1))
    pred = torch.stack(probs, dim=1)
    pred = (pred + 1e-8) / (pred.sum(dim=1, keepdim=True) + 1e-8 * pred.shape[1])
    target = stats.hist_prob.view(1, -1)
    return (target * (target / pred).log()).sum(dim=1)


def score_space(z: torch.Tensor, stats: SpaceStats, args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    mse_t = point_mse_by_time(z, stats)
    mse = mse_t.mean(dim=1)
    abs_t = None
    out: Dict[str, torch.Tensor] = {
        "mse": mse,
        "rmse": mse.clamp_min(0.0).sqrt(),
        "var_weighted_mse": (mse_t * stats.var_weight.view(1, -1)).mean(dim=1),
    }
    if any(k in SPACE_METRICS for k in ("mae", "pinball_q10", "pinball_q50", "pinball_q90")):
        abs_t = expected_abs(z, stats)
    out["mae"] = abs_t.mean(dim=1) if abs_t is not None else expected_abs(z, stats).mean(dim=1)
    out["pinball_q10"] = expected_pinball(z, stats, 0.10).mean(dim=1)
    out["pinball_q50"] = expected_pinball(z, stats, 0.50).mean(dim=1)
    out["pinball_q90"] = expected_pinball(z, stats, 0.90).mean(dim=1)

    sign_z = torch.sign(z)
    match = torch.where(
        sign_z > 0,
        stats.pos_frac_t.view(1, -1),
        torch.where(sign_z < 0, stats.neg_frac_t.view(1, -1), stats.zero_frac_t.view(1, -1)),
    )
    out["direction_loss"] = 1.0 - match.mean(dim=1)

    unit_center = normalized_centered(z)
    unit = normalized(z)
    out["corr_loss"] = 1.0 - unit_center.matmul(stats.label_unit_center_mean)
    out["cosine_loss"] = 1.0 - unit.matmul(stats.label_unit_mean)
    out["mean_gap"] = (z.mean(dim=1) - stats.path_mean_mean).abs()
    out["std_gap"] = (per_path_std(z) - stats.path_std_mean).abs()
    out["energy_gap"] = (z.pow(2).mean(dim=1).sqrt() - stats.path_energy_mean).abs()
    out["wasserstein_proxy"] = (torch.sort(z, dim=1).values - stats.sorted_path_mean.view(1, -1)).abs().mean(dim=1)
    out["hist_kl"] = hist_kl(z, stats)

    patches = patch_view(z, int(args.patch_size))
    patch_mean = patches.mean(dim=2)
    patch_std = (patches - patch_mean.unsqueeze(2)).pow(2).mean(dim=2).sqrt()
    out["patch_mean_mse"] = (
        patch_mean.pow(2)
        - 2.0 * patch_mean * stats.patch_mean_mean.view(1, -1)
        + stats.patch_mean_sq_mean.view(1, -1)
    ).mean(dim=1)
    out["patch_std_gap"] = (patch_std - stats.patch_std_mean.view(1, -1)).abs().mean(dim=1)

    haar = haar_transform(z)
    out["haar_mse"] = (
        haar.pow(2) - 2.0 * haar * stats.haar_mean.view(1, -1) + stats.haar_sq_mean.view(1, -1)
    ).mean(dim=1)
    low = ema_filter(z, args.ema_alpha)
    high = z - low
    out["lowpass_mse"] = (
        low.pow(2) - 2.0 * low * stats.low_mean.view(1, -1) + stats.low_sq_mean.view(1, -1)
    ).mean(dim=1)
    out["highpass_mse"] = (
        high.pow(2) - 2.0 * high * stats.high_mean.view(1, -1) + stats.high_sq_mean.view(1, -1)
    ).mean(dim=1)
    return out


def score_freq(x0: torch.Tensor, stats: FreqStats) -> Dict[str, torch.Tensor]:
    fft = torch.fft.rfft(x0, dim=1, norm="ortho")
    loss = fft.abs().pow(2) - 2.0 * torch.real(fft * torch.conj(stats.fft_mean).view(1, -1)) + stats.fft_abs2_mean.view(1, -1)
    mag = fft.abs()
    mag_loss = mag.pow(2) - 2.0 * mag * stats.mag_mean.view(1, -1) + stats.mag_sq_mean.view(1, -1)
    phase_unit = fft / mag.clamp_min(1e-12)
    power = mag.pow(2)
    prob = power / power.sum(dim=1, keepdim=True).clamp_min(1e-12)
    centroid = (prob * stats.freq_index.view(1, -1)).sum(dim=1) / max(1, stats.freq_index.numel() - 1)
    entropy = -(prob * (prob + 1e-12).log()).sum(dim=1) / math.log(max(2, stats.freq_index.numel()))
    return {
        "full_mse": loss.mean(dim=1),
        "dc_mse": loss[:, stats.dc_mask].mean(dim=1),
        "low_mse": loss[:, stats.low_mask].mean(dim=1),
        "high_mse": loss[:, stats.high_mask].mean(dim=1),
        "mag_full_mse": mag_loss.mean(dim=1),
        "mag_low_mse": mag_loss[:, stats.low_mask].mean(dim=1),
        "mag_high_mse": mag_loss[:, stats.high_mask].mean(dim=1),
        "phase_cos_loss": 1.0 - torch.real(phase_unit * torch.conj(stats.phase_unit_mean).view(1, -1)).mean(dim=1),
        "centroid_gap": (centroid - stats.centroid_mean).abs(),
        "entropy_gap": (entropy - stats.entropy_mean).abs(),
    }


def score_advanced(x0: torch.Tensor, stats: AdvancedStats, args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    centered = x0 - stats.label_mean.view(1, -1)
    proj = centered.matmul(stats.components)
    proj_mse = proj.pow(2) - 2.0 * proj * stats.proj_mean.view(1, -1) + stats.proj_sq_mean.view(1, -1)
    top = proj[:, 0]
    emb = cp_embedding(x0, args.ema_alpha)
    emb_mse = emb.pow(2) - 2.0 * emb * stats.label_embedding_mean.view(1, -1) + stats.label_embedding_sq_mean.view(1, -1)
    emb_unit = normalized_centered(emb)

    x_small = downsample_path(x0, int(args.advanced_align_len))
    proto = stats.prototypes
    proto_dist = (x_small[:, None, :] - proto[None, :, :]).pow(2).mean(dim=2)
    proto_weight = torch.softmax(-proto_dist / max(float(args.advanced_softmin_tau), 1e-6), dim=1)
    peaks = torch.argmax(x_small.abs(), dim=1).to(x0.dtype)
    time_gap = (peaks[:, None] - stats.prototype_peaks.view(1, -1)).abs() / max(1, x_small.shape[1] - 1)

    proj_values = x0.matmul(stats.projection_vectors.transpose(0, 1))
    sliced = expected_abs_projections(proj_values, stats.projection_sorted, stats.projection_prefix).mean(dim=1)

    out: Dict[str, torch.Tensor] = {
        "quad:qdf_lowrank_mse": (proj_mse * stats.component_weight.view(1, -1)).sum(dim=1),
        "transform:top_component_mse": proj_mse[:, 0],
        "transform:top_component_mae": expected_abs_1d(top, stats.top_sorted, stats.top_prefix),
        "cp:filterbank_mse": emb_mse.mean(dim=1),
        "cp:filterbank_corr_loss": 1.0 - emb_unit.matmul(stats.label_embedding_unit_mean),
        "align:dilate_shape_proto": (proto_weight * proto_dist).sum(dim=1),
        "align:dilate_time_proto": (proto_weight * time_gap).sum(dim=1),
        "dist:sliced_wasserstein": sliced,
        "dist:sinkhorn_proto": softmin(proto_dist, args.advanced_softmin_tau, dim=1),
    }
    if bool(args.advanced_exact_softdtw):
        sdtw = batched_soft_dtw(x_small, proto, args.advanced_softdtw_gamma)
        out["align:soft_dtw_proto"] = softmin(sdtw, args.advanced_softmin_tau, dim=1)
    else:
        out["align:soft_dtw_proto"] = softmin(proto_dist, args.advanced_softmin_tau, dim=1)
    return out


def parse_csv_list(value: str, defaults: Sequence[str], valid: Sequence[str] | None = None) -> List[str]:
    if value and value.strip().lower() in {"none", "off", "false", "0"}:
        items = []
    elif not value or value.strip().lower() == "all":
        items = list(defaults)
    else:
        items = [x.strip() for x in value.split(",") if x.strip()]
    if valid is not None:
        unknown = [x for x in items if x not in valid]
        if unknown:
            raise ValueError(f"unknown items: {unknown}; valid choices are {list(valid)}")
    return items


def parse_order_list(value: str) -> List[str]:
    raw = value.strip() if value else ",".join(DEFAULT_TIME_SPACES)
    out: List[str] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        int(item)
        out.append(str(int(item)))
    return out


def feature_names(args: argparse.Namespace) -> List[str]:
    if hasattr(args, "_dag_feature_names") and args._dag_feature_names:
        names = list(args._dag_feature_names)
        if args.feature_limit:
            keep = set(x.strip() for x in args.feature_limit.split(",") if x.strip())
            names = [x for x in names if x in keep]
        return names
    spaces = parse_order_list(args.orders)
    time_metrics = parse_csv_list(args.time_losses, SPACE_METRICS, SPACE_METRICS)
    freq_metrics = parse_csv_list(args.freq_losses, FREQ_METRICS, FREQ_METRICS)
    names = [f"{space}:{metric}" for space in spaces for metric in time_metrics]
    names.extend([f"freq:{metric}" for metric in freq_metrics])
    if args.feature_limit:
        keep = set(x.strip() for x in args.feature_limit.split(",") if x.strip())
        names = [x for x in names if x in keep]
    return names


def needed_order_list(args: argparse.Namespace, names: Sequence[str]) -> List[str]:
    out: List[str] = []
    for name in names:
        space = name.split(":", 1)[0]
        if is_int_space(space) and space not in out:
            out.append(space)
    if out:
        return out
    return parse_order_list(args.orders)


def load_algorithm_graph(path: Path | None) -> Dict[str, object] | None:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def score_chunk(
    idx: torch.Tensor,
    buckets: torch.Tensor,
    stats_by_space: Dict[str, SpaceStats],
    freq_stats: FreqStats,
    advanced_stats: AdvancedStats | None,
    names: Sequence[str],
    anchor_mean: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    x0 = buckets[idx]
    spaces: Dict[str, torch.Tensor] = {}
    values: Dict[str, torch.Tensor] = {}
    needed_spaces = {name.split(":", 1)[0] for name in names if is_int_space(name.split(":", 1)[0])}
    for space in needed_spaces:
        spaces[space] = apply_order(x0, int(space), anchor_mean)
        metric_scores = score_space(spaces[space], stats_by_space[space], args)
        for metric, score in metric_scores.items():
            values[f"{space}:{metric}"] = score
    if any(name.startswith("freq:") for name in names):
        freq_scores = score_freq(x0, freq_stats)
        for metric, score in freq_scores.items():
            values[f"freq:{metric}"] = score
    if advanced_stats is not None:
        values.update(score_advanced(x0, advanced_stats, args))
    missing = [name for name in names if name not in values]
    if missing:
        raise KeyError(f"DAG requested unsupported loss features: {missing}")
    return torch.stack([values[name] for name in names], dim=1)


class StreamStats:
    def __init__(self, num_features: int, device: torch.device) -> None:
        self.count = 0
        self.sum = torch.zeros(num_features, device=device, dtype=torch.float64)
        self.outer = torch.zeros((num_features, num_features), device=device, dtype=torch.float64)

    def update(self, scores: torch.Tensor) -> None:
        x = scores.to(torch.float64)
        self.count += int(x.shape[0])
        self.sum += x.sum(dim=0)
        self.outer += x.transpose(0, 1).matmul(x)

    def corr(self) -> List[List[float]]:
        mean = self.sum / max(1, self.count)
        cov = self.outer / max(1, self.count) - mean.view(-1, 1) * mean.view(1, -1)
        var = torch.diag(cov).clamp_min(0.0)
        denom = torch.sqrt(var.view(-1, 1) * var.view(1, -1))
        corr = torch.where(denom > 1e-30, cov / denom, torch.zeros_like(cov))
        corr.fill_diagonal_(1.0)
        return corr.detach().cpu().numpy().astype(float).tolist()


def corr_from_scores(scores: np.ndarray) -> List[List[float]]:
    mat = np.nan_to_num(np.corrcoef(scores, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(mat, 1.0)
    return mat.astype(float).tolist()


def topk_overlap(scores: np.ndarray, top_frac: float) -> List[List[float]]:
    n, m = scores.shape
    k = max(1, int(round(n * float(top_frac))))
    masks = []
    for j in range(m):
        order = np.argsort(scores[:, j])[:k]
        mask = np.zeros(n, dtype=bool)
        mask[order] = True
        masks.append(mask)
    out = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        denom = max(1, int(masks[i].sum()))
        for j in range(m):
            out[i, j] = float(np.sum(masks[i] & masks[j]) / denom)
    return out.tolist()


def preference_rank(name: str) -> int:
    try:
        return PREFERENCE.index(name)
    except ValueError:
        return len(PREFERENCE)


def redundant_components(names: Sequence[str], corr: Sequence[Sequence[float]], threshold: float) -> List[List[str]]:
    arr = np.asarray(corr, dtype=np.float64)
    seen = set()
    comps: List[List[str]] = []
    for i in range(len(names)):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(names[cur])
            for j in range(len(names)):
                if j not in seen and abs(float(arr[cur, j])) >= threshold:
                    seen.add(j)
                    stack.append(j)
        comps.append(sorted(comp, key=preference_rank))
    return sorted(comps, key=lambda x: preference_rank(x[0]))


def greedy_selection(names: Sequence[str], corr: Sequence[Sequence[float]], k: int, anchors: Iterable[str]) -> List[str]:
    arr = np.asarray(corr, dtype=np.float64)
    selected = [x for x in anchors if x in names]
    if not selected and names:
        selected.append(sorted(names, key=preference_rank)[0])
    while len(selected) < min(int(k), len(names)):
        best = None
        for name in names:
            if name in selected:
                continue
            i = names.index(name)
            distances = [1.0 - abs(float(arr[i, names.index(chosen)])) for chosen in selected]
            score = (min(distances), sum(distances) / len(distances), -preference_rank(name), name)
            if best is None or score > best:
                best = score
        if best is None:
            break
        selected.append(best[3])
    return selected


def selected_pairwise_corr(names: Sequence[str], corr: Sequence[Sequence[float]], selected: Sequence[str]) -> List[Dict[str, float | str]]:
    arr = np.asarray(corr, dtype=np.float64)
    rows: List[Dict[str, float | str]] = []
    for i, a in enumerate(selected):
        ia = names.index(a)
        for b in selected[i + 1 :]:
            ib = names.index(b)
            rows.append({"a": a, "b": b, "corr": float(arr[ia, ib]), "abs_corr": abs(float(arr[ia, ib]))})
    return rows


def generate_indices(
    method: str,
    engine: torch.quasirandom.SobolEngine | None,
    generator: torch.Generator,
    count: int,
    horizon: int,
    bucket_count: int,
    device: torch.device,
) -> torch.Tensor:
    if method == "sobol":
        assert engine is not None
        u = engine.draw(count).to(device=device, dtype=torch.float32)
        return torch.floor(u * float(bucket_count)).to(torch.long).clamp_(0, bucket_count - 1)
    if method == "uniform":
        return torch.randint(bucket_count, (count, horizon), device=device, generator=generator, dtype=torch.long)
    raise ValueError(f"unknown sample method: {method}")


def analyze_variable(
    y_np: np.ndarray,
    anchor_np: np.ndarray,
    name: str,
    args: argparse.Namespace,
    device: torch.device,
    var_seed: int,
) -> Dict[str, object]:
    t0 = time.time()
    bucket_np, q05, q95 = make_buckets(
        y_np.reshape(-1),
        args.bucket_count,
        args.epsilon,
        args.max_bucket_count,
        args.q_low,
        args.q_high,
        include_zero=not args.no_include_zero,
    )
    y0 = torch.as_tensor(y_np, device=device, dtype=torch.float32)
    anchor = torch.as_tensor(anchor_np, device=device, dtype=torch.float32)
    buckets = torch.as_tensor(bucket_np, device=device, dtype=torch.float32)
    names = feature_names(args)

    prep_t0 = time.time()
    order_list = needed_order_list(args, names)
    label_spaces = {
        space: apply_order(y0, int(space), anchor)
        for space in order_list
    }
    stats_by_space = {space: build_space_stats(values, args) for space, values in label_spaces.items()}
    freq_stats = build_freq_stats(y0, args)
    advanced_stats = build_advanced_stats(y0, args) if any(not (is_int_space(name.split(":", 1)[0]) or name.startswith("freq:")) for name in names) else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prep_seconds = time.time() - prep_t0

    stats = StreamStats(len(names), device)
    store_scores = args.samples <= args.store_scores_limit
    stored: List[np.ndarray] = []
    engine = None
    if args.sample_method == "sobol":
        engine = torch.quasirandom.SobolEngine(dimension=y0.shape[1], scramble=True, seed=int(var_seed))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(var_seed))
    zero_idx = int(np.argmin(np.abs(bucket_np))) if np.any(np.isclose(bucket_np, 0.0)) else None
    anchor_mean = anchor.mean()

    score_t0 = time.time()
    for start in range(0, args.samples, args.chunk_size):
        count = min(args.chunk_size, args.samples - start)
        idx = generate_indices(args.sample_method, engine, generator, count, y0.shape[1], len(bucket_np), device)
        if start == 0 and zero_idx is not None:
            idx[0, :] = int(zero_idx)
        scores = score_chunk(idx, buckets, stats_by_space, freq_stats, advanced_stats, names, anchor_mean, args)
        stats.update(scores)
        if store_scores:
            stored.append(scores.detach().cpu().numpy().astype(np.float32))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    score_seconds = time.time() - score_t0

    if store_scores:
        score_np = np.concatenate(stored, axis=0)
        corr = corr_from_scores(score_np)
        overlap = topk_overlap(score_np, args.top_frac)
    else:
        corr = stats.corr()
        overlap = []

    comps = redundant_components(names, corr, args.abs_corr_threshold)
    anchors = [x.strip() for x in args.anchors.split(",") if x.strip()]
    selected = greedy_selection(names, corr, args.select_k, anchors)
    pairs = selected_pairwise_corr(names, corr, selected)
    return {
        "name": name,
        "q05": float(q05),
        "q95": float(q95),
        "bucket_count_actual": int(len(bucket_np)),
        "samples": int(args.samples),
        "sample_method": args.sample_method,
        "feature_count": int(len(names)),
        "features": names,
        "corr": corr,
        "topk_overlap": overlap,
        "topk_exact": bool(store_scores),
        "redundant_components": comps,
        "selected_combo": selected,
        "selected_pairwise_corr": pairs,
        "selected_mean_abs_corr": float(np.mean([x["abs_corr"] for x in pairs])) if pairs else 0.0,
        "timing_seconds": {
            "precompute": float(prep_seconds),
            "scoring": float(score_seconds),
            "total": float(time.time() - t0),
        },
    }


def select_variable_indices(columns: Sequence[str], spec: str) -> List[int]:
    if not spec.strip():
        return list(range(len(columns)))
    out: List[int] = []
    name_to_idx = {name: i for i, name in enumerate(columns)}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        out.append(name_to_idx[item] if item in name_to_idx else int(item))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Expanded GPU loss-bank landscape sampler.")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--y-key", default="y")
    parser.add_argument("--anchor-key", default="anchor")
    parser.add_argument("--columns-key", default="columns")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--bucket-count", type=int, default=11)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--max-bucket-count", type=int, default=257)
    parser.add_argument("--q-low", type=float, default=0.05)
    parser.add_argument("--q-high", type=float, default=0.95)
    parser.add_argument("--no-include-zero", action="store_true")
    parser.add_argument("--sample-method", choices=["sobol", "uniform"], default="sobol")
    parser.add_argument("--top-frac", type=float, default=0.2)
    parser.add_argument("--store-scores-limit", type=int, default=500000)
    parser.add_argument("--abs-corr-threshold", type=float, default=0.75)
    parser.add_argument("--select-k", type=int, default=8)
    parser.add_argument("--anchors", default="0:mse,1:mse,freq:low_mse")
    parser.add_argument("--orders", default="-1,0,1", help="Comma-separated integer time-domain orders, e.g. -1,0,1,2.")
    parser.add_argument("--time-losses", default="all", help="Comma-separated time-domain loss names or 'all'.")
    parser.add_argument("--freq-losses", default="all", help="Comma-separated frequency loss names or 'all'.")
    parser.add_argument("--loss-registry", type=Path, help="Optional loss registry JSON. Defaults to registries/loss_bank_core.json.")
    parser.add_argument("--algorithm-graph", type=Path, help="Optional DAG JSON. When set, feature_order in the DAG is authoritative.")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--hist-bins", type=int, default=32)
    parser.add_argument("--hist-q-low", type=float, default=0.01)
    parser.add_argument("--hist-q-high", type=float, default=0.99)
    parser.add_argument("--ema-alpha", type=float, default=0.30)
    parser.add_argument("--freq-low-frac", type=float, default=0.15)
    parser.add_argument("--freq-high-frac", type=float, default=0.50)
    parser.add_argument("--feature-limit", default="", help="Optional comma-separated feature allow-list.")
    parser.add_argument("--advanced-rank", type=int, default=8)
    parser.add_argument("--advanced-prototypes", type=int, default=8)
    parser.add_argument("--advanced-projections", type=int, default=16)
    parser.add_argument("--advanced-align-len", type=int, default=32)
    parser.add_argument("--advanced-softmin-tau", type=float, default=0.05)
    parser.add_argument("--advanced-softdtw-gamma", type=float, default=0.10)
    parser.add_argument("--advanced-exact-softdtw", action="store_true", help="Use batched soft-DTW for align:soft_dtw_proto; otherwise use the fast prototype proxy.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variables", default="", help="Comma-separated variable names or 0-based indices.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    registry = load_loss_registry(args.loss_registry)
    graph = load_algorithm_graph(args.algorithm_graph)
    global SPACE_METRICS, FREQ_METRICS, PREFERENCE
    SPACE_METRICS = metric_names(registry, "time_metrics")
    FREQ_METRICS = metric_names(registry, "frequency_metrics")
    PREFERENCE = preference(registry, PREFERENCE)
    if graph is not None:
        args._dag_feature_names = [str(row["name"]) for row in graph.get("feature_order", [])]
        if not args._dag_feature_names:
            raise ValueError(f"algorithm graph has no feature_order: {args.algorithm_graph}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device if args.device != "cuda" else "cuda:0")
    y, anchor, columns = load_arrays(args)
    var_indices = select_variable_indices(columns, args.variables)
    result: Dict[str, object] = {
        "backend": "torch-expanded-loss-bank",
        "device": str(device),
        "algorithm_graph": str(args.algorithm_graph) if args.algorithm_graph else None,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "loss_bank": {
            "registry": registry.get("_path"),
            "spaces": needed_order_list(args, feature_names(args)),
            "space_metrics": parse_csv_list(args.time_losses, SPACE_METRICS, SPACE_METRICS) if graph is None else sorted({name.split(":", 1)[1] for name in feature_names(args) if is_int_space(name.split(":", 1)[0])}),
            "frequency_metrics": parse_csv_list(args.freq_losses, FREQ_METRICS, FREQ_METRICS) if graph is None else [name.split(":", 1)[1] for name in feature_names(args) if name.startswith("freq:")],
            "advanced_features": [name for name in feature_names(args) if not (is_int_space(name.split(":", 1)[0]) or name.startswith("freq:"))],
            "feature_count": len(feature_names(args)),
        },
        "shape": {
            "num_windows": int(y.shape[0]),
            "pred_len": int(y.shape[1]),
            "num_variables": int(y.shape[2]),
        },
        "variables": {},
    }
    run_t0 = time.time()
    for offset, c in enumerate(var_indices):
        name = columns[c] if c < len(columns) else str(c)
        result["variables"][str(c)] = analyze_variable(
            y[:, :, c],
            anchor[:, c],
            name=name,
            args=args,
            device=device,
            var_seed=args.seed + 1009 * offset + 17 * c,
        )
    result["timing_seconds"] = {"total": float(time.time() - run_t0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "device": str(device),
                "feature_count": result["loss_bank"]["feature_count"],
                "shape": result["shape"],
                "variables": len(var_indices),
                "seconds": result["timing_seconds"]["total"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

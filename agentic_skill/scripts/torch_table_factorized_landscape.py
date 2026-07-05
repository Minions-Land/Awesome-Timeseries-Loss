#!/usr/bin/env python
"""GPU table-factorized multi-order loss landscape sampler.

This is the scalable implementation path for the multi-order loss workflow.
It precomputes variable-wise loss tables over the training windows, then scores
Sobol/QMC candidate forecast paths in GPU chunks by lookup and reduction.

The implementation intentionally never materializes samples x windows x horizon.
For common local losses the sampled scoring cost is O(samples * horizon * losses)
after the training-window dimension has been reduced into lookup tables.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    import torch
except Exception as exc:  # pragma: no cover - exercised on machines without torch.
    raise SystemExit(
        "torch_table_factorized_landscape.py requires PyTorch. "
        "Use a CUDA environment such as /root/.venvs/modernopt-cu124/bin/python "
        "on this machine, or run table_factorized_landscape.py as the CPU fallback. "
        f"Import error: {type(exc).__name__}: {exc}"
    )


BASE_FEATURES = [
    "0:mse",
    "0:mae",
    "0:huber",
    "0:direction_loss",
    "peak:weighted_mse",
    "1:mse",
    "1:mae",
    "1:direction_loss",
    "-1:mse",
]

FREQ_FEATURES = ["freq:low_mse", "freq:high_mse"]
EMA_FEATURES = ["ema_trend:mse", "ema_seasonal:mse"]

PREFERENCE = [
    "0:mse",
    "1:mse",
    "freq:low_mse",
    "freq:high_mse",
    "ema_trend:mse",
    "ema_seasonal:mse",
    "peak:weighted_mse",
    "0:huber",
    "0:mae",
    "1:mae",
    "0:direction_loss",
    "1:direction_loss",
    "-1:mse",
]


def load_arrays(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not args.npz:
        raise ValueError("provide --npz")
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
        raw_cols = data[args.columns_key].tolist()
        columns = [str(x) for x in raw_cols]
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


def huber(diff: torch.Tensor, delta: float) -> torch.Tensor:
    abs_diff = diff.abs()
    quad = torch.minimum(abs_diff, torch.tensor(float(delta), device=diff.device, dtype=diff.dtype))
    lin = abs_diff - quad
    return 0.5 * quad.pow(2) + float(delta) * lin


def ema_filter(x: torch.Tensor, alpha: float) -> torch.Tensor:
    parts = [x[:, 0]]
    prev = parts[0]
    a = float(alpha)
    for t in range(1, x.shape[1]):
        prev = a * x[:, t] + (1.0 - a) * prev
        parts.append(prev)
    return torch.stack(parts, dim=1)


def build_tables(
    y: torch.Tensor,
    anchor: torch.Tensor,
    buckets: torch.Tensor,
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    # y: (N,H), anchor: (N,), buckets: (K,)
    device = y.device
    n, h = y.shape
    k = buckets.numel()
    dtype = torch.float32
    time_chunk = max(1, int(args.table_time_chunk))
    pair_chunk = max(1, int(args.pair_time_chunk))

    y_mean = y.mean(dim=0)
    y_sq_mean = y.pow(2).mean(dim=0)
    u0_mse = buckets.view(1, k).pow(2) - 2.0 * y_mean.view(h, 1) * buckets.view(1, k) + y_sq_mean.view(h, 1)
    u0_mae = torch.empty((h, k), device=device, dtype=dtype)
    u0_huber = torch.empty((h, k), device=device, dtype=dtype)
    u0_dir = torch.empty((h, k), device=device, dtype=dtype)
    peak = torch.empty((h, k), device=device, dtype=dtype)

    peak_threshold = torch.quantile(y.reshape(-1).abs(), float(args.peak_quantile))
    weights = 1.0 + float(args.peak_weight) * (y.abs() >= peak_threshold).to(dtype)
    for t0 in range(0, h, time_chunk):
        t1 = min(h, t0 + time_chunk)
        yc = y[:, t0:t1].transpose(0, 1)  # T,N
        diff = buckets.view(1, k, 1) - yc.unsqueeze(1)
        u0_mae[t0:t1] = diff.abs().mean(dim=2)
        u0_huber[t0:t1] = huber(diff, args.huber_delta).mean(dim=2)
        u0_dir[t0:t1] = 1.0 - (torch.sign(buckets.view(1, k, 1)) == torch.sign(yc.unsqueeze(1))).float().mean(dim=2)
        wc = weights[:, t0:t1].transpose(0, 1)
        peak[t0:t1] = (wc.unsqueeze(1) * diff.pow(2)).sum(dim=2) / wc.sum(dim=1, keepdim=True).clamp_min(1e-12)

    dy = torch.empty_like(y)
    dy[:, 0] = y[:, 0] - anchor
    dy[:, 1:] = y[:, 1:] - y[:, :-1]

    first_diff = buckets.view(k, 1) - anchor.view(1, n)
    true_first = dy[:, 0].view(1, n)
    fd = first_diff - true_first
    u1_mse = fd.pow(2).mean(dim=1)
    u1_mae = fd.abs().mean(dim=1)
    u1_dir = 1.0 - (torch.sign(first_diff) == torch.sign(true_first)).float().mean(dim=1)

    pair_diff = buckets.view(1, k) - buckets.view(k, 1)  # prev,cur -> cur-prev
    dy_tail = dy[:, 1:]
    dy_mean = dy_tail.mean(dim=0)
    dy_sq_mean = dy_tail.pow(2).mean(dim=0)
    p1_mse = (
        pair_diff.view(1, k, k).pow(2)
        - 2.0 * dy_mean.view(h - 1, 1, 1) * pair_diff.view(1, k, k)
        + dy_sq_mean.view(h - 1, 1, 1)
    )
    p1_mae = torch.empty((h - 1, k, k), device=device, dtype=dtype)
    p1_dir = torch.empty((h - 1, k, k), device=device, dtype=dtype)
    for t0 in range(0, h - 1, pair_chunk):
        t1 = min(h - 1, t0 + pair_chunk)
        yc = dy_tail[:, t0:t1].transpose(0, 1)  # T,N
        diff = pair_diff.view(1, k, k, 1) - yc.view(t1 - t0, 1, 1, n)
        p1_mae[t0:t1] = diff.abs().mean(dim=3)
        p1_dir[t0:t1] = 1.0 - (torch.sign(pair_diff).view(1, k, k, 1) == torch.sign(yc).view(t1 - t0, 1, 1, n)).float().mean(dim=3)

    cy = torch.cumsum(y, dim=1)
    out: Dict[str, torch.Tensor] = {
        "u0_mse": u0_mse.contiguous(),
        "u0_mae": u0_mae.contiguous(),
        "u0_huber": u0_huber.contiguous(),
        "u0_dir": u0_dir.contiguous(),
        "peak": peak.contiguous(),
        "u1_mse": u1_mse.contiguous(),
        "u1_mae": u1_mae.contiguous(),
        "u1_dir": u1_dir.contiguous(),
        "p1_mse": p1_mse.contiguous(),
        "p1_mae": p1_mae.contiguous(),
        "p1_dir": p1_dir.contiguous(),
        "cy_mean": cy.mean(dim=0).contiguous(),
        "cy_sq_mean": cy.pow(2).mean(dim=0).contiguous(),
    }

    if not args.no_frequency:
        label_fft = torch.fft.rfft(y, dim=1, norm="ortho")
        out["fft_mean"] = label_fft.mean(dim=0).contiguous()
        out["fft_abs2_mean"] = label_fft.abs().pow(2).mean(dim=0).contiguous()
        f = label_fft.shape[1]
        low_count = max(1, int(round(max(1, f - 1) * float(args.freq_low_frac))))
        high_count = max(1, int(round(max(1, f - 1) * float(args.freq_high_frac))))
        low = torch.zeros(f, device=device, dtype=torch.bool)
        high = torch.zeros(f, device=device, dtype=torch.bool)
        if f <= 2:
            low[:] = True
        else:
            low[1 : min(f, 1 + low_count)] = True
        high[max(0, f - high_count) : f] = True
        out["freq_low_mask"] = low
        out["freq_high_mask"] = high

    if not args.no_ema:
        trend = ema_filter(y, args.ema_alpha)
        seasonal = y - trend
        out["ema_trend_mean"] = trend.mean(dim=0).contiguous()
        out["ema_trend_sq_mean"] = trend.pow(2).mean(dim=0).contiguous()
        out["ema_season_mean"] = seasonal.mean(dim=0).contiguous()
        out["ema_season_sq_mean"] = seasonal.pow(2).mean(dim=0).contiguous()

    return out


def active_features(args: argparse.Namespace) -> List[str]:
    features = list(BASE_FEATURES)
    if not args.no_frequency:
        features.extend(FREQ_FEATURES)
    if not args.no_ema:
        features.extend(EMA_FEATURES)
    return features


def score_chunk(
    idx: torch.Tensor,
    buckets: torch.Tensor,
    tables: Dict[str, torch.Tensor],
    features: Sequence[str],
    args: argparse.Namespace,
) -> torch.Tensor:
    # idx: B,H bucket indices.
    bsz, h = idx.shape
    device = idx.device
    time = torch.arange(h, device=device).view(1, h)
    vals = buckets[idx]
    scores: List[torch.Tensor] = []

    feature_to_score: Dict[str, torch.Tensor] = {
        "0:mse": tables["u0_mse"][time, idx].mean(dim=1),
        "0:mae": tables["u0_mae"][time, idx].mean(dim=1),
        "0:huber": tables["u0_huber"][time, idx].mean(dim=1),
        "0:direction_loss": tables["u0_dir"][time, idx].mean(dim=1),
        "peak:weighted_mse": tables["peak"][time, idx].mean(dim=1),
    }

    if h > 1:
        pair_t = torch.arange(h - 1, device=device).view(1, h - 1)
        prev = idx[:, :-1]
        cur = idx[:, 1:]
        one_mse = tables["u1_mse"][idx[:, 0]] + tables["p1_mse"][pair_t, prev, cur].sum(dim=1)
        one_mae = tables["u1_mae"][idx[:, 0]] + tables["p1_mae"][pair_t, prev, cur].sum(dim=1)
        one_dir = tables["u1_dir"][idx[:, 0]] + tables["p1_dir"][pair_t, prev, cur].sum(dim=1)
    else:
        one_mse = tables["u1_mse"][idx[:, 0]]
        one_mae = tables["u1_mae"][idx[:, 0]]
        one_dir = tables["u1_dir"][idx[:, 0]]
    feature_to_score["1:mse"] = one_mse / float(h)
    feature_to_score["1:mae"] = one_mae / float(h)
    feature_to_score["1:direction_loss"] = one_dir / float(h)

    cvals = torch.cumsum(vals, dim=1)
    feature_to_score["-1:mse"] = (
        cvals.pow(2)
        - 2.0 * cvals * tables["cy_mean"].view(1, h)
        + tables["cy_sq_mean"].view(1, h)
    ).mean(dim=1)

    if "freq:low_mse" in features or "freq:high_mse" in features:
        fft_vals = torch.fft.rfft(vals, dim=1, norm="ortho")
        freq_loss = (
            fft_vals.abs().pow(2)
            - 2.0 * torch.real(fft_vals * torch.conj(tables["fft_mean"]).view(1, -1))
            + tables["fft_abs2_mean"].view(1, -1)
        )
        low = tables["freq_low_mask"]
        high = tables["freq_high_mask"]
        feature_to_score["freq:low_mse"] = freq_loss[:, low].mean(dim=1)
        feature_to_score["freq:high_mse"] = freq_loss[:, high].mean(dim=1)

    if "ema_trend:mse" in features or "ema_seasonal:mse" in features:
        trend = ema_filter(vals, args.ema_alpha)
        seasonal = vals - trend
        feature_to_score["ema_trend:mse"] = (
            trend.pow(2)
            - 2.0 * trend * tables["ema_trend_mean"].view(1, h)
            + tables["ema_trend_sq_mean"].view(1, h)
        ).mean(dim=1)
        feature_to_score["ema_seasonal:mse"] = (
            seasonal.pow(2)
            - 2.0 * seasonal * tables["ema_season_mean"].view(1, h)
            + tables["ema_season_sq_mean"].view(1, h)
        ).mean(dim=1)

    for feature in features:
        scores.append(feature_to_score[feature])
    return torch.stack(scores, dim=1)


class StreamStats:
    def __init__(self, num_features: int, device: torch.device) -> None:
        self.num_features = int(num_features)
        self.device = device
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


class StreamingTopK:
    def __init__(self, num_features: int, k: int, device: torch.device) -> None:
        self.num_features = int(num_features)
        self.k = int(k)
        self.device = device
        self.vals = [torch.empty(0, device=device, dtype=torch.float32) for _ in range(num_features)]
        self.ids = [torch.empty(0, device=device, dtype=torch.long) for _ in range(num_features)]

    def update(self, scores: torch.Tensor, global_start: int) -> None:
        if self.k <= 0:
            return
        ids = torch.arange(global_start, global_start + scores.shape[0], device=self.device, dtype=torch.long)
        for j in range(self.num_features):
            vals = torch.cat([self.vals[j], scores[:, j].detach()])
            all_ids = torch.cat([self.ids[j], ids])
            keep = min(self.k, vals.numel())
            top_vals, order = torch.topk(vals, k=keep, largest=False, sorted=False)
            self.vals[j] = top_vals
            self.ids[j] = all_ids[order]

    def overlap(self) -> List[List[float]]:
        id_sets = [set(x.detach().cpu().numpy().astype(np.int64).tolist()) for x in self.ids]
        m = self.num_features
        out = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            denom = max(1, len(id_sets[i]))
            for j in range(m):
                out[i, j] = len(id_sets[i].intersection(id_sets[j])) / float(denom)
        return out.tolist()


def corr_from_scores(scores: np.ndarray) -> List[List[float]]:
    if scores.shape[0] < 2:
        return np.eye(scores.shape[1]).tolist()
    corr = np.nan_to_num(np.corrcoef(scores, rowvar=False), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(float).tolist()


def topk_overlap_from_scores(scores: np.ndarray, top_frac: float) -> List[List[float]]:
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


def redundant_components(features: Sequence[str], corr: Sequence[Sequence[float]], threshold: float) -> List[List[str]]:
    corr_arr = np.asarray(corr, dtype=np.float64)
    seen = set()
    comps: List[List[str]] = []
    for i in range(len(features)):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp: List[str] = []
        while stack:
            cur = stack.pop()
            comp.append(features[cur])
            for j in range(len(features)):
                if j not in seen and abs(float(corr_arr[cur, j])) >= threshold:
                    seen.add(j)
                    stack.append(j)
        comps.append(sorted(comp, key=preference_rank))
    return sorted(comps, key=lambda x: preference_rank(x[0]))


def preference_rank(feature: str) -> int:
    try:
        return PREFERENCE.index(feature)
    except ValueError:
        return len(PREFERENCE)


def greedy_selection(
    features: Sequence[str],
    corr: Sequence[Sequence[float]],
    k: int,
    anchors: Iterable[str],
) -> List[str]:
    corr_arr = np.asarray(corr, dtype=np.float64)
    selected = [x for x in anchors if x in features]
    if not selected and features:
        selected.append(sorted(features, key=preference_rank)[0])
    while len(selected) < min(int(k), len(features)):
        best = None
        for feature in features:
            if feature in selected:
                continue
            i = features.index(feature)
            distances = [1.0 - abs(float(corr_arr[i, features.index(chosen)])) for chosen in selected]
            score = (
                min(distances),
                sum(distances) / max(1, len(distances)),
                -preference_rank(feature),
                feature,
            )
            if best is None or score > best:
                best = score
        if best is None:
            break
        selected.append(best[3])
    return selected


def selected_pairwise_corr(features: Sequence[str], corr: Sequence[Sequence[float]], selected: Sequence[str]) -> List[Dict[str, float | str]]:
    corr_arr = np.asarray(corr, dtype=np.float64)
    rows: List[Dict[str, float | str]] = []
    for i, a in enumerate(selected):
        ia = features.index(a)
        for b in selected[i + 1 :]:
            ib = features.index(b)
            rows.append({"a": a, "b": b, "corr": float(corr_arr[ia, ib]), "abs_corr": abs(float(corr_arr[ia, ib]))})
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
        idx = torch.floor(u * float(bucket_count)).to(torch.long).clamp_(0, bucket_count - 1)
        return idx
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
    y = torch.as_tensor(y_np, device=device, dtype=torch.float32)
    anchor = torch.as_tensor(anchor_np, device=device, dtype=torch.float32)
    buckets = torch.as_tensor(bucket_np, device=device, dtype=torch.float32)
    features = active_features(args)

    table_t0 = time.time()
    tables = build_tables(y, anchor, buckets, args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    table_seconds = time.time() - table_t0

    stats = StreamStats(len(features), device)
    store_scores = args.samples <= args.store_scores_limit
    stored: List[np.ndarray] = []
    requested_top_k = max(1, int(round(args.samples * args.top_frac)))
    effective_top_k = min(requested_top_k, int(args.max_topk_size))
    streamer = StreamingTopK(len(features), effective_top_k, device) if not store_scores else None

    engine = None
    if args.sample_method == "sobol":
        engine = torch.quasirandom.SobolEngine(dimension=y.shape[1], scramble=True, seed=int(var_seed))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(var_seed))

    zero_idx = None
    if np.any(np.isclose(bucket_np, 0.0)):
        zero_idx = int(np.argmin(np.abs(bucket_np)))

    score_t0 = time.time()
    for start in range(0, args.samples, args.chunk_size):
        count = min(args.chunk_size, args.samples - start)
        idx = generate_indices(args.sample_method, engine, generator, count, y.shape[1], len(bucket_np), device)
        if start == 0 and zero_idx is not None:
            idx[0, :] = int(zero_idx)
        scores = score_chunk(idx, buckets, tables, features, args)
        stats.update(scores)
        if store_scores:
            stored.append(scores.detach().cpu().numpy().astype(np.float32))
        else:
            assert streamer is not None
            streamer.update(scores, start)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    score_seconds = time.time() - score_t0

    if store_scores:
        score_np = np.concatenate(stored, axis=0)
        corr = corr_from_scores(score_np)
        overlap = topk_overlap_from_scores(score_np, args.top_frac)
    else:
        corr = stats.corr()
        assert streamer is not None
        overlap = streamer.overlap()

    comps = redundant_components(features, corr, args.abs_corr_threshold)
    anchors = [x.strip() for x in args.anchors.split(",") if x.strip()]
    selected = greedy_selection(features, corr, args.select_k, anchors)
    pairs = selected_pairwise_corr(features, corr, selected)
    mean_abs_corr = float(np.mean([x["abs_corr"] for x in pairs])) if pairs else 0.0

    return {
        "name": name,
        "q05": float(q05),
        "q95": float(q95),
        "bucket_count_actual": int(len(bucket_np)),
        "samples": int(args.samples),
        "sample_method": args.sample_method,
        "features": features,
        "corr": corr,
        "topk_overlap": overlap,
        "topk_requested": int(requested_top_k),
        "topk_effective": int(effective_top_k if not store_scores else requested_top_k),
        "topk_exact": bool(store_scores),
        "redundant_components": comps,
        "selected_combo": selected,
        "selected_pairwise_corr": pairs,
        "selected_mean_abs_corr": mean_abs_corr,
        "timing_seconds": {
            "tables": float(table_seconds),
            "scoring": float(score_seconds),
            "total": float(time.time() - t0),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GPU table-factorized multi-order loss landscape sampler.")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--y-key", default="y")
    parser.add_argument("--anchor-key", default="anchor")
    parser.add_argument("--columns-key", default="columns")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--bucket-count", type=int, default=11)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--max-bucket-count", type=int, default=257)
    parser.add_argument("--q-low", type=float, default=0.05)
    parser.add_argument("--q-high", type=float, default=0.95)
    parser.add_argument("--no-include-zero", action="store_true")
    parser.add_argument("--sample-method", choices=["sobol", "uniform"], default="sobol")
    parser.add_argument("--top-frac", type=float, default=0.2)
    parser.add_argument("--store-scores-limit", type=int, default=2000000)
    parser.add_argument("--max-topk-size", type=int, default=200000)
    parser.add_argument("--abs-corr-threshold", type=float, default=0.75)
    parser.add_argument("--select-k", type=int, default=5)
    parser.add_argument("--anchors", default="0:mse,1:mse")
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--peak-quantile", type=float, default=0.90)
    parser.add_argument("--peak-weight", type=float, default=2.0)
    parser.add_argument("--no-frequency", action="store_true")
    parser.add_argument("--freq-low-frac", type=float, default=0.15)
    parser.add_argument("--freq-high-frac", type=float, default=0.50)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--ema-alpha", type=float, default=0.30)
    parser.add_argument("--table-time-chunk", type=int, default=64)
    parser.add_argument("--pair-time-chunk", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variables", default="", help="Comma-separated variable names or 0-based indices to analyze.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def select_variable_indices(columns: Sequence[str], spec: str) -> List[int]:
    if not spec.strip():
        return list(range(len(columns)))
    out: List[int] = []
    name_to_idx = {name: i for i, name in enumerate(columns)}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        if item in name_to_idx:
            out.append(name_to_idx[item])
        else:
            out.append(int(item))
    return out


def main() -> None:
    args = build_parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device if args.device != "cuda" else "cuda:0")
    y, anchor, columns = load_arrays(args)
    var_indices = select_variable_indices(columns, args.variables)
    result: Dict[str, object] = {
        "backend": "torch",
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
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
                "device": result["device"],
                "shape": result["shape"],
                "variables": len(var_indices),
                "seconds": result["timing_seconds"]["total"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

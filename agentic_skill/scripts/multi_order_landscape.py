#!/usr/bin/env python
"""Variable-wise multi-order loss landscape sampler.

This script is intentionally lightweight: it depends only on numpy and the
standard library so agents can reuse or patch it inside ModernTSF workflows.

Expected real-data input:
  npz["y"]      -> (num_windows, pred_len, num_variables)
  npz["anchor"] -> (num_windows, num_variables), optional
"""

from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np


ORDERS = (-1, 0, 1)
METRICS = ("mse", "mae", "corr_loss", "std_gap", "direction_loss")


def robust_buckets(values, bucket_count, epsilon, max_bucket_count, q_low, q_high, include_zero=True):
    lo = float(np.quantile(values, q_low))
    hi = float(np.quantile(values, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        center = float(np.nanmedian(values)) if np.isfinite(np.nanmedian(values)) else 0.0
        lo, hi = center - 1.0, center + 1.0
    if epsilon is not None and epsilon > 0:
        count = int(np.ceil((hi - lo) / float(epsilon))) + 1
        count = max(2, min(count, int(max_bucket_count)))
    else:
        count = int(bucket_count)
    buckets = np.linspace(lo, hi, count, dtype=np.float64)
    if include_zero and lo <= 0.0 <= hi and not np.any(np.isclose(buckets, 0.0)):
        buckets = np.sort(np.unique(np.concatenate([buckets, np.array([0.0])])))
    return buckets


def latin_hypercube_indices(samples, dims, bucket_count, rng):
    # Marginally stratified integer bucket ids in each dimension.
    out = np.empty((samples, dims), dtype=np.int64)
    for d in range(dims):
        u = (np.arange(samples, dtype=np.float64) + rng.random(samples)) / float(samples)
        rng.shuffle(u)
        idx = np.floor(u * bucket_count).astype(np.int64)
        out[:, d] = np.clip(idx, 0, bucket_count - 1)
    return out


def uniform_indices(samples, dims, bucket_count, rng):
    return rng.randint(0, bucket_count, size=(samples, dims))


def sample_candidates(buckets, pred_len, samples, method, rng):
    bucket_count = len(buckets)
    if method == "lhs":
        idx = latin_hypercube_indices(samples, pred_len, bucket_count, rng)
    elif method == "uniform":
        idx = uniform_indices(samples, pred_len, bucket_count, rng)
    else:
        raise ValueError("unknown sampling method: {}".format(method))
    candidates = buckets[idx]
    if np.any(np.isclose(buckets, 0.0)):
        candidates[0, :] = 0.0
    return candidates.astype(np.float64)


def order_transform_pred(pred, anchor, order):
    # pred: (B, H), anchor: (N,)
    if order == 0:
        return pred[:, None, :]
    if order == -1:
        return np.cumsum(pred, axis=1)[:, None, :]
    if order == 1:
        b, h = pred.shape
        n = anchor.shape[0]
        out = np.empty((b, n, h), dtype=np.float64)
        out[:, :, 0] = pred[:, None, 0] - anchor[None, :]
        if h > 1:
            out[:, :, 1:] = (pred[:, 1:] - pred[:, :-1])[:, None, :]
        return out
    raise ValueError("unknown order: {}".format(order))


def order_transform_true(y, anchor, order):
    # y: (N, H), anchor: (N,)
    if order == 0:
        return y
    if order == -1:
        return np.cumsum(y, axis=1)
    if order == 1:
        out = np.empty_like(y, dtype=np.float64)
        out[:, 0] = y[:, 0] - anchor
        if y.shape[1] > 1:
            out[:, 1:] = y[:, 1:] - y[:, :-1]
        return out
    raise ValueError("unknown order: {}".format(order))


def corr_loss(pred_order, true_order):
    # pred_order: (B, 1 or N, H), true_order: (N, H)
    pred = pred_order
    true = true_order[None, :, :]
    if pred.shape[1] == 1:
        pred = np.repeat(pred, true_order.shape[0], axis=1)
    pred_c = pred - pred.mean(axis=2, keepdims=True)
    true_c = true - true.mean(axis=2, keepdims=True)
    cov = np.mean(pred_c * true_c, axis=2)
    den = np.sqrt(np.mean(pred_c ** 2, axis=2)) * np.sqrt(np.mean(true_c ** 2, axis=2))
    corr = np.zeros_like(cov)
    np.divide(cov, den, out=corr, where=den > 1e-12)
    return 1.0 - np.nan_to_num(corr).mean(axis=1)


def compute_metric_scores(pred_order, true_order, metric):
    true = true_order[None, :, :]
    pred = pred_order
    if pred.shape[1] == 1:
        pred = np.repeat(pred, true_order.shape[0], axis=1)
    diff = pred - true
    if metric == "mse":
        return np.mean(diff ** 2, axis=(1, 2))
    if metric == "mae":
        return np.mean(np.abs(diff), axis=(1, 2))
    if metric == "corr_loss":
        return corr_loss(pred_order, true_order)
    if metric == "std_gap":
        pred_std = np.std(pred, axis=2)
        true_std = np.std(true, axis=2)
        return np.mean(np.abs(pred_std - true_std), axis=1)
    if metric == "direction_loss":
        return 1.0 - np.mean(np.sign(pred) == np.sign(true), axis=(1, 2))
    raise ValueError("unknown metric: {}".format(metric))


def compute_scores_for_variable(y_c, anchor_c, candidates, batch_size):
    feature_names = []
    score_blocks = []
    for order in ORDERS:
        true_order = order_transform_true(y_c, anchor_c, order)
        for metric in METRICS:
            vals = []
            for start in range(0, candidates.shape[0], batch_size):
                pred = candidates[start:start + batch_size]
                pred_order = order_transform_pred(pred, anchor_c, order)
                vals.append(compute_metric_scores(pred_order, true_order, metric))
            feature_names.append("{}:{}".format(order, metric))
            score_blocks.append(np.concatenate(vals, axis=0))
    scores = np.stack(score_blocks, axis=1)
    return feature_names, scores


def corr_matrix(scores):
    if scores.shape[0] < 2:
        return np.eye(scores.shape[1]).tolist()
    mat = np.corrcoef(scores, rowvar=False)
    mat = np.nan_to_num(mat)
    return mat.tolist()


def topk_overlap(scores, top_frac):
    n, m = scores.shape
    k = max(1, int(round(n * top_frac)))
    masks = []
    for j in range(m):
        order = np.argsort(scores[:, j])
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        masks.append(mask)
    out = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        denom = max(1, int(masks[i].sum()))
        for j in range(m):
            out[i, j] = float(np.sum(masks[i] & masks[j]) / float(denom))
    return out.tolist()


def redundant_components(feature_names, corr, threshold):
    corr_arr = np.asarray(corr)
    seen = set()
    comps = []
    for i, name in enumerate(feature_names):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(feature_names[cur])
            for j in range(len(feature_names)):
                if j not in seen and abs(corr_arr[cur, j]) >= threshold:
                    seen.add(j)
                    stack.append(j)
        comps.append(comp)
    return comps


def pareto_mask(scores, feature_idx):
    # All selected scores are minimized. O(n^2), intended for sampled summaries.
    vals = scores[:, feature_idx]
    n = vals.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominates_i = np.all(vals <= vals[i], axis=1) & np.any(vals < vals[i], axis=1)
        if np.any(dominates_i):
            mask[i] = False
    return mask


def analyze_variable(y_c, anchor_c, args, rng):
    buckets = robust_buckets(
        y_c.reshape(-1),
        args.bucket_count,
        args.epsilon,
        args.max_bucket_count,
        args.q_low,
        args.q_high,
        include_zero=True,
    )
    candidates = sample_candidates(buckets, y_c.shape[1], args.samples, args.sample_method, rng)
    feature_names, scores = compute_scores_for_variable(y_c, anchor_c, candidates, args.batch_size)
    corr = corr_matrix(scores)
    overlap = topk_overlap(scores, args.top_frac)
    components = redundant_components(feature_names, corr, args.abs_corr_threshold)
    selected_idx = [feature_names.index(x) for x in feature_names if x in args.pareto_features]
    if not selected_idx:
        selected_idx = list(range(min(4, len(feature_names))))
    p_mask = pareto_mask(scores, selected_idx)
    return {
        "q05": float(np.quantile(y_c, args.q_low)),
        "q95": float(np.quantile(y_c, args.q_high)),
        "bucket_count_actual": int(len(buckets)),
        "samples": int(args.samples),
        "feature_names": feature_names,
        "corr": corr,
        "topk_overlap": overlap,
        "redundant_components": components,
        "pareto_features": [feature_names[i] for i in selected_idx],
        "pareto_fraction": float(np.mean(p_mask)),
    }


def make_demo(seed):
    rng = np.random.RandomState(seed)
    n, h, c = 80, 24, 3
    anchors = rng.normal(size=(n, c))
    y = np.zeros((n, h, c), dtype=np.float64)
    for j in range(c):
        drift = 0.02 * (j + 1)
        noise = rng.normal(scale=0.3 + 0.1 * j, size=(n, h))
        seasonal = 0.2 * np.sin(np.linspace(0, 2 * np.pi, h))[None, :]
        y[:, :, j] = anchors[:, j:j + 1] + drift * np.arange(1, h + 1)[None, :] + seasonal + noise
    return y, anchors


def load_arrays(args):
    if args.demo:
        return make_demo(args.seed)
    if not args.npz:
        raise ValueError("provide --demo or --npz")
    data = np.load(str(args.npz))
    y = np.asarray(data[args.y_key], dtype=np.float64)
    if y.ndim != 3:
        raise ValueError("y must have shape (num_windows, pred_len, num_variables)")
    if args.anchor_key and args.anchor_key in data:
        anchor = np.asarray(data[args.anchor_key], dtype=np.float64)
    else:
        anchor = np.zeros((y.shape[0], y.shape[2]), dtype=np.float64)
    if anchor.shape != (y.shape[0], y.shape[2]):
        raise ValueError("anchor must have shape (num_windows, num_variables)")
    return y, anchor


def build_parser():
    parser = argparse.ArgumentParser(description="Sample a variable-wise multi-order loss landscape.")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--npz", type=Path)
    parser.add_argument("--y-key", default="y")
    parser.add_argument("--anchor-key", default="anchor")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--bucket-count", type=int, default=11)
    parser.add_argument("--epsilon", type=float, help="Optional bucket precision inside q_low/q_high; overrides --bucket-count per variable.")
    parser.add_argument("--max-bucket-count", type=int, default=257)
    parser.add_argument("--sample-method", choices=["lhs", "uniform"], default="lhs")
    parser.add_argument("--q-low", type=float, default=0.05)
    parser.add_argument("--q-high", type=float, default=0.95)
    parser.add_argument("--top-frac", type=float, default=0.2)
    parser.add_argument("--abs-corr-threshold", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--pareto-features", nargs="*", default=["0:mse", "1:mse", "0:std_gap", "0:corr_loss"])
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    rng = np.random.RandomState(args.seed)
    y, anchor = load_arrays(args)
    results = {
        "shape": {"num_windows": int(y.shape[0]), "pred_len": int(y.shape[1]), "num_variables": int(y.shape[2])},
        "variables": {},
    }
    for c in range(y.shape[2]):
        results["variables"][str(c)] = analyze_variable(y[:, :, c], anchor[:, c], args, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "shape": results["shape"]}, indent=2))


if __name__ == "__main__":
    main()

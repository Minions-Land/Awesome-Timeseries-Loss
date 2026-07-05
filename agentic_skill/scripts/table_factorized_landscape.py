#!/usr/bin/env python
"""Table-factorized multi-order loss landscape sampler.

This prototype demonstrates the scalable algorithm: average over training
windows first to build unary/pairwise/prefix loss tables, then score sampled
candidate paths by lookup and reduction. A CUDA version should replace numpy
arrays with torch tensors and the indexing calls with torch.gather/advanced
indexing; it should not reintroduce samples x windows x horizon tensors.
"""

from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np


FEATURES = (
    "0:mse",
    "0:mae",
    "0:direction_loss",
    "1:mse",
    "1:mae",
    "1:direction_loss",
    "-1:mse",
)


def make_demo(seed):
    rng = np.random.RandomState(seed)
    n, h, c = 128, 48, 2
    anchor = rng.normal(size=(n, c))
    y = np.zeros((n, h, c), dtype=np.float64)
    for j in range(c):
        noise = rng.normal(scale=0.25 + 0.1 * j, size=(n, h))
        wave = 0.25 * np.sin(np.linspace(0, 3 * np.pi, h))[None, :]
        trend = 0.01 * (j + 1) * np.arange(1, h + 1)[None, :]
        y[:, :, j] = anchor[:, j:j + 1] + wave + trend + noise
    return y, anchor


def load_arrays(args):
    if args.demo:
        return make_demo(args.seed)
    data = np.load(str(args.npz))
    y = np.asarray(data[args.y_key], dtype=np.float64)
    if args.anchor_key and args.anchor_key in data:
        anchor = np.asarray(data[args.anchor_key], dtype=np.float64)
    else:
        anchor = np.zeros((y.shape[0], y.shape[2]), dtype=np.float64)
    return y, anchor


def buckets_for(values, bucket_count, q_low, q_high, include_zero=True):
    lo = float(np.quantile(values, q_low))
    hi = float(np.quantile(values, q_high))
    if lo == hi or not np.isfinite(lo) or not np.isfinite(hi):
        lo, hi = -1.0, 1.0
    buckets = np.linspace(lo, hi, int(bucket_count), dtype=np.float64)
    if include_zero and lo <= 0 <= hi and not np.any(np.isclose(buckets, 0.0)):
        # For exact prefix-state DP prefer an epsilon grid aligned to zero.
        # For sampled scoring, an off-grid zero is harmless.
        buckets = np.sort(np.unique(np.concatenate([buckets, np.array([0.0])])))
    return buckets


def lhs_indices(samples, horizon, bucket_count, rng):
    out = np.empty((samples, horizon), dtype=np.int64)
    for t in range(horizon):
        u = (np.arange(samples, dtype=np.float64) + rng.random(samples)) / float(samples)
        rng.shuffle(u)
        out[:, t] = np.minimum(bucket_count - 1, np.floor(u * bucket_count).astype(np.int64))
    return out


def build_tables(y, anchor, buckets):
    # y: (N,H), anchor: (N,), buckets: (K,)
    n, h = y.shape
    k = len(buckets)
    u0_mse = np.empty((h, k), dtype=np.float64)
    u0_mae = np.empty((h, k), dtype=np.float64)
    u0_dir = np.empty((h, k), dtype=np.float64)
    for t in range(h):
        diff = buckets[:, None] - y[None, :, t]
        u0_mse[t] = np.mean(diff * diff, axis=1)
        u0_mae[t] = np.mean(np.abs(diff), axis=1)
        u0_dir[t] = 1.0 - np.mean(np.sign(buckets[:, None]) == np.sign(y[None, :, t]), axis=1)

    dy = np.empty_like(y)
    dy[:, 0] = y[:, 0] - anchor
    dy[:, 1:] = y[:, 1:] - y[:, :-1]

    u1_mse = np.empty((k,), dtype=np.float64)
    u1_mae = np.empty((k,), dtype=np.float64)
    u1_dir = np.empty((k,), dtype=np.float64)
    first_diff = buckets[:, None] - anchor[None, :]
    true_first = dy[:, 0]
    fd = first_diff - true_first[None, :]
    u1_mse[:] = np.mean(fd * fd, axis=1)
    u1_mae[:] = np.mean(np.abs(fd), axis=1)
    u1_dir[:] = 1.0 - np.mean(np.sign(first_diff) == np.sign(true_first[None, :]), axis=1)

    p1_mse = np.empty((h - 1, k, k), dtype=np.float64)
    p1_mae = np.empty((h - 1, k, k), dtype=np.float64)
    p1_dir = np.empty((h - 1, k, k), dtype=np.float64)
    pair_diff = buckets[None, :] - buckets[:, None]  # prev x cur -> cur - prev
    for t in range(1, h):
        d = pair_diff[:, :, None] - dy[None, None, :, t]
        p1_mse[t - 1] = np.mean(d * d, axis=2)
        p1_mae[t - 1] = np.mean(np.abs(d), axis=2)
        p1_dir[t - 1] = 1.0 - np.mean(np.sign(pair_diff[:, :, None]) == np.sign(dy[None, None, :, t]), axis=2)

    cy = np.cumsum(y, axis=1)
    cy_mean = cy.mean(axis=0)
    cy_sq_mean = (cy * cy).mean(axis=0)

    return {
        "u0_mse": u0_mse,
        "u0_mae": u0_mae,
        "u0_dir": u0_dir,
        "u1_mse": u1_mse,
        "u1_mae": u1_mae,
        "u1_dir": u1_dir,
        "p1_mse": p1_mse,
        "p1_mae": p1_mae,
        "p1_dir": p1_dir,
        "cy_mean": cy_mean,
        "cy_sq_mean": cy_sq_mean,
    }


def score_indices(idx, buckets, tables):
    s, h = idx.shape
    time = np.arange(h)
    vals = buckets[idx]
    prev = idx[:, :-1]
    cur = idx[:, 1:]
    pair_t = np.arange(h - 1)

    scores = []
    scores.append(tables["u0_mse"][time[None, :], idx].mean(axis=1))
    scores.append(tables["u0_mae"][time[None, :], idx].mean(axis=1))
    scores.append(tables["u0_dir"][time[None, :], idx].mean(axis=1))

    one_mse = tables["u1_mse"][idx[:, 0]] + tables["p1_mse"][pair_t[None, :], prev, cur].sum(axis=1)
    one_mae = tables["u1_mae"][idx[:, 0]] + tables["p1_mae"][pair_t[None, :], prev, cur].sum(axis=1)
    one_dir = tables["u1_dir"][idx[:, 0]] + tables["p1_dir"][pair_t[None, :], prev, cur].sum(axis=1)
    scores.extend([one_mse / h, one_mae / h, one_dir / h])

    cvals = np.cumsum(vals, axis=1)
    # mean_n (cvals - cy)^2 = cvals^2 - 2*cvals*E[cy] + E[cy^2]
    minus_mse = (cvals * cvals - 2.0 * cvals * tables["cy_mean"][None, :] + tables["cy_sq_mean"][None, :]).mean(axis=1)
    scores.append(minus_mse)
    return np.stack(scores, axis=1)


def corr_matrix(scores):
    return np.nan_to_num(np.corrcoef(scores, rowvar=False)).tolist()


def topk_overlap(scores, top_frac):
    n, m = scores.shape
    k = max(1, int(round(n * top_frac)))
    masks = []
    for j in range(m):
        order = np.argsort(scores[:, j])
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        masks.append(mask)
    out = np.empty((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            out[i, j] = np.mean(masks[i] & masks[j]) / max(1e-12, np.mean(masks[i]))
    return out.tolist()


def analyze_var(y, anchor, args, rng):
    buckets = buckets_for(y.reshape(-1), args.bucket_count, args.q_low, args.q_high)
    tables = build_tables(y, anchor, buckets)
    idx = lhs_indices(args.samples, y.shape[1], len(buckets), rng)
    if np.any(np.isclose(buckets, 0.0)):
        zero_idx = int(np.argmin(np.abs(buckets)))
        idx[0, :] = zero_idx
    scores = score_indices(idx, buckets, tables)
    return {
        "q05": float(np.quantile(y, args.q_low)),
        "q95": float(np.quantile(y, args.q_high)),
        "bucket_count_actual": int(len(buckets)),
        "features": list(FEATURES),
        "corr": corr_matrix(scores),
        "topk_overlap": topk_overlap(scores, args.top_frac),
    }


def build_parser():
    parser = argparse.ArgumentParser(description="Table-factorized multi-order loss landscape sampler.")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--npz", type=Path)
    parser.add_argument("--y-key", default="y")
    parser.add_argument("--anchor-key", default="anchor")
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--bucket-count", type=int, default=11)
    parser.add_argument("--q-low", type=float, default=0.05)
    parser.add_argument("--q-high", type=float, default=0.95)
    parser.add_argument("--top-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    y, anchor = load_arrays(args)
    rng = np.random.RandomState(args.seed)
    result = {
        "shape": {"num_windows": int(y.shape[0]), "pred_len": int(y.shape[1]), "num_variables": int(y.shape[2])},
        "variables": {},
    }
    for c in range(y.shape[2]):
        result["variables"][str(c)] = analyze_var(y[:, :, c], anchor[:, c], args, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "shape": result["shape"]}, indent=2))


if __name__ == "__main__":
    main()

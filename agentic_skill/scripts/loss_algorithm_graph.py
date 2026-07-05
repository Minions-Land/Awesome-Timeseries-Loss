#!/usr/bin/env python
"""Generate the multi-order loss algorithm graph.

The graph is a machine-readable contract for the GPU workflow:

1. build reusable intermediates once;
2. derive dependent losses from those intermediates;
3. keep a stable loss index order;
4. stream the score matrix into a correlation estimator.

This file does not run the expensive GPU kernels. It defines the DAG that those
kernels should follow.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from loss_registry import advanced_entries, load_loss_registry, metric_names


DEFAULT_TIME_SPACES = ["-1", "0", "1"]
TIME_METRICS = [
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

@dataclass
class Node:
    id: str
    op: str
    inputs: List[str]
    outputs: List[str]
    shape: str
    gpu_plan: str
    notes: str = ""


@dataclass
class Feature:
    index: int
    name: str
    space: str
    metric: str
    source_node: str
    dependency: str
    exactness: str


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


def time_feature_names(spaces: Sequence[str], metrics: Sequence[str]) -> List[str]:
    return [f"{space}:{metric}" for space in spaces for metric in metrics]


def freq_feature_names(metrics: Sequence[str]) -> List[str]:
    return [f"freq:{metric}" for metric in metrics]


def build_features(
    include_advanced: bool,
    spaces: Sequence[str],
    time_metrics: Sequence[str],
    freq_metrics: Sequence[str],
    advanced_rows: Sequence[Dict[str, object]],
) -> List[Feature]:
    names = time_feature_names(spaces, time_metrics) + freq_feature_names(freq_metrics)
    features: List[Feature] = []
    for i, name in enumerate(names):
        space, metric = name.split(":", 1)
        if metric in {"mse", "rmse", "var_weighted_mse"}:
            dep = "point_moments"
            exact = "exact after label moment precompute"
        elif metric in {"mae", "pinball_q10", "pinball_q50", "pinball_q90"}:
            dep = "sorted_cdf"
            exact = "exact via sorted CDF/prefix sums"
        elif metric == "direction_loss":
            dep = "sign_counts"
            exact = "exact via sign-count tables"
        elif metric in {"corr_loss", "cosine_loss"}:
            dep = "normalized_label_vectors"
            exact = "exact average similarity after label vector precompute"
        elif metric in {"mean_gap", "std_gap", "energy_gap", "wasserstein_proxy", "hist_kl"}:
            dep = "path_distribution_stats"
            exact = "distribution proxy; no samples x windows tensor"
        elif metric.startswith("patch_"):
            dep = "patch_stats"
            exact = "patch-stat proxy"
        elif metric in {"haar_mse", "lowpass_mse", "highpass_mse"}:
            dep = "fixed_filter_stats"
            exact = "exact for fixed linear filter MSE"
        elif space == "freq":
            dep = "fft_stats"
            exact = "exact/proxy depending on metric"
        else:
            dep = "space_values"
            exact = "proxy"
        features.append(
            Feature(
                index=i,
                name=name,
                space=space,
                metric=metric,
                source_node=f"loss.{space}.{metric}",
                dependency=dep,
                exactness=exact,
            )
        )
    if include_advanced:
        base = len(features)
        for j, row in enumerate(advanced_rows):
            name = str(row["name"])
            note = str(row.get("description", "advanced loss slot"))
            space, metric = name.split(":", 1)
            if space == "align":
                dep = "prototype_cost_matrix -> wavefront_dp"
                exact = "exact against prototypes; set P=N for full exact"
            elif space == "dist":
                dep = "embedding_cost_matrix -> sinkhorn_or_projection"
                exact = "prototype/projection OT proxy; full exact is chunked B x N"
            elif space == "cp":
                dep = "filterbank_conv"
                exact = "exact for fixed/frozen filters"
            elif space in {"quad", "transform"}:
                dep = "linear_or_lowrank_transform"
                exact = "exact for fixed transform"
            else:
                dep = "advanced"
                exact = "proxy"
            features.append(
                Feature(
                    index=base + j,
                    name=name,
                    space=space,
                    metric=metric,
                    source_node=f"loss.{space}.{metric}",
                    dependency=dep,
                    exactness=exact,
                )
            )
    return features


def build_nodes(include_advanced: bool, spaces: Sequence[str], time_metrics: Sequence[str], freq_metrics: Sequence[str]) -> List[Node]:
    nodes = [
        Node(
            id="input.train_windows",
            op="load_npz",
            inputs=["y[N,H,C]", "anchor[N,C]"],
            outputs=["y_c[N,H]", "anchor_c[N]"],
            shape="per variable",
            gpu_plan="load one variable to GPU; shard variables/tickers across GPUs",
        ),
        Node(
            id="grid.variable_buckets",
            op="quantile_grid",
            inputs=["y_c"],
            outputs=["bucket_values[K]"],
            shape="K per variable",
            gpu_plan="q05/q95 on train split; optional epsilon-derived K",
        ),
        Node(
            id="sample.indices",
            op="sobol_or_uniform",
            inputs=["bucket_values", "samples S", "horizon H"],
            outputs=["idx[B,H]"],
            shape="streamed chunks B x H",
            gpu_plan="SobolEngine draws chunks; convert to bucket ids on GPU",
        ),
        Node(
            id="candidate.x0",
            op="gather",
            inputs=["idx[B,H]", "bucket_values[K]"],
            outputs=["x0[B,H]"],
            shape="B x H",
            gpu_plan="torch advanced indexing; no training-window dimension",
        ),
        Node(
            id="candidate.views",
            op="multi_order_transform",
            inputs=["x0[B,H]", "mean(anchor_c)"],
            outputs=[f"x{space}[B,H]" for space in spaces],
            shape=f"{len(spaces)} x B x H",
            gpu_plan="negative orders use repeated cumsum; positive orders use anchored repeated finite differences; 0 view reused",
            notes="Global shape losses use mean-anchor proxy for positive orders; exact local tables can keep anchor tables.",
        ),
        Node(
            id="label.views",
            op="multi_order_transform",
            inputs=["y_c[N,H]", "anchor_c[N]"],
            outputs=[f"y{space}[N,H]" for space in spaces],
            shape=f"{len(spaces)} x N x H, precompute only",
            gpu_plan="computed once per variable",
        ),
        Node(
            id="precompute.point_moments",
            op="moments",
            inputs=["label.views"],
            outputs=["E[y_t]", "E[y_t^2]", "Var[y_t]"],
            shape="3 x H",
            gpu_plan="reductions over N",
            notes="MSE -> RMSE and variance-weighted MSE reuse this node.",
        ),
        Node(
            id="precompute.sorted_cdf",
            op="sort_prefix",
            inputs=["label.views"],
            outputs=["sorted_y[t,N]", "prefix_sum_y[t,N+1]"],
            shape="3 x H x N",
            gpu_plan="sort once per variable/view; MAE and pinball are searchsorted + gather",
        ),
        Node(
            id="precompute.sign_counts",
            op="sign_histogram",
            inputs=["label.views"],
            outputs=["pos_frac[t]", "neg_frac[t]", "zero_frac[t]"],
            shape="3 x H",
            gpu_plan="reductions over N",
        ),
        Node(
            id="precompute.normalized_vectors",
            op="normalize_reduce",
            inputs=["label.views"],
            outputs=["E[centered_unit_y]", "E[unit_y]"],
            shape="3 x H",
            gpu_plan="one normalization over labels; corr/cosine becomes matvec",
        ),
        Node(
            id="precompute.path_distribution",
            op="path_stats",
            inputs=["label.views"],
            outputs=["mean/std/energy refs", "mean_sorted_path", "hist_prob"],
            shape="3 x H or bins",
            gpu_plan="sort/hist/reductions over labels once",
        ),
        Node(
            id="precompute.patch_stats",
            op="patch_reduce",
            inputs=["label.views"],
            outputs=["patch_mean moments", "patch_std refs"],
            shape="3 x Patches",
            gpu_plan="reshape to patches; reductions over N",
        ),
        Node(
            id="precompute.fixed_filter_stats",
            op="fixed_filters",
            inputs=["label.views"],
            outputs=["haar moments", "lowpass moments", "highpass moments"],
            shape="3 x H",
            gpu_plan="fixed Haar/EMA filters; reductions over N",
        ),
        Node(
            id="precompute.fft_stats",
            op="rfft_reduce",
            inputs=["y0[N,H]"],
            outputs=["FFT moments", "magnitude moments", "phase refs", "spectral refs"],
            shape="F = floor(H/2)+1",
            gpu_plan="torch.fft.rfft once per variable",
            notes="Skipped when no frequency metrics are selected.",
        ),
        Node(
            id="loss.point_family",
            op="derive_losses",
            inputs=["candidate.views", "point_moments", "sorted_cdf", "sign_counts"],
            outputs=["mse/rmse/mae/pinball/direction scores"],
            shape="B x M_point",
            gpu_plan="elementwise ops, searchsorted, gather, reductions",
        ),
        Node(
            id="loss.shape_family",
            op="derive_losses",
            inputs=["candidate.views", "normalized_vectors", "path_distribution"],
            outputs=["corr/cosine/mean/std/energy/wasserstein/hist scores"],
            shape="B x M_shape",
            gpu_plan="matvec, sort over H, bucketize, reductions",
        ),
        Node(
            id="loss.patch_filter_family",
            op="derive_losses",
            inputs=["candidate.views", "patch_stats", "fixed_filter_stats"],
            outputs=["patch/Haar/lowpass/highpass scores"],
            shape="B x M_filter",
            gpu_plan="reshape, fixed filters, elementwise moment formulas",
        ),
        Node(
            id="loss.frequency_family",
            op="derive_losses",
            inputs=["x0[B,H]", "fft_stats"],
            outputs=["frequency scores"],
            shape="B x 10",
            gpu_plan="rFFT per candidate chunk; band masks and spectral reductions",
        ),
        Node(
            id="scores.concat",
            op="concat",
            inputs=["loss.*"],
            outputs=["score_chunk[B,M]"],
            shape="B x M",
            gpu_plan="stable feature index order from feature_order",
        ),
        Node(
            id="corr.streaming",
            op="streaming_moments",
            inputs=["score_chunk[B,M]"],
            outputs=["sum[M]", "outer[M,M]", "corr[M,M]"],
            shape="M x M",
            gpu_plan="score.T @ score per chunk; no need to retain all S",
        ),
    ]
    if include_advanced:
        nodes.extend(
            [
                Node(
                    id="precompute.label_prototypes",
                    op="cluster_or_select_prototypes",
                    inputs=["label.views", "y0"],
                    outputs=["proto[P,H]", "proto_embeddings[P,D]"],
                    shape="P << N",
                    gpu_plan="k-means/k-medoids/offline clustering; P controls DP/OT cost",
                ),
                Node(
                    id="advanced.quadratic_transform",
                    op="lowrank_quadratic",
                    inputs=["x0[B,H]", "label covariance / components"],
                    outputs=["QDF/TransDF scores"],
                    shape="B x M_quad",
                    gpu_plan="low-rank matmul U^T x, then weighted quadratic",
                ),
                Node(
                    id="advanced.cp_filterbank",
                    op="conv1d_filterbank",
                    inputs=["x0[B,H]", "frozen filters[F,L]"],
                    outputs=["CP filter scores"],
                    shape="B x F x H",
                    gpu_plan="torch conv1d; label filter moments precomputed",
                ),
                Node(
                    id="advanced.alignment_dp",
                    op="wavefront_softdtw_dilate",
                    inputs=["x0/downsampled[B,H']", "proto[P,H']"],
                    outputs=["SoftDTW/DILATE scores"],
                    shape="B x P x H' x H'",
                    gpu_plan="batched cdist/GEMM for costs; anti-diagonal DP; reduce over P",
                ),
                Node(
                    id="advanced.ot_sinkhorn",
                    op="sinkhorn_or_sliced_wasserstein",
                    inputs=["candidate embeddings[B,D]", "proto embeddings[P,D]"],
                    outputs=["DistDF/OT scores"],
                    shape="B x P",
                    gpu_plan="cost matrix via matmul/cdist; Sinkhorn logsumexp iterations or random projections",
                ),
            ]
        )
    return nodes


def build_edges(nodes: Sequence[Node]) -> List[Dict[str, str]]:
    node_ids = {n.id for n in nodes}
    producer: Dict[str, str] = {}
    for node in nodes:
        for out in node.outputs:
            producer[out] = node.id
    edges: List[Dict[str, str]] = []
    for node in nodes:
        for inp in node.inputs:
            if inp in producer and producer[inp] != node.id:
                edges.append({"from": producer[inp], "to": node.id, "artifact": inp})
    # Add semantic edges for grouped artifacts.
    semantic = [
        ("input.train_windows", "grid.variable_buckets"),
        ("grid.variable_buckets", "sample.indices"),
        ("sample.indices", "candidate.x0"),
        ("candidate.x0", "candidate.views"),
        ("input.train_windows", "label.views"),
        ("label.views", "precompute.point_moments"),
        ("label.views", "precompute.sorted_cdf"),
        ("label.views", "precompute.sign_counts"),
        ("label.views", "precompute.normalized_vectors"),
        ("label.views", "precompute.path_distribution"),
        ("label.views", "precompute.patch_stats"),
        ("label.views", "precompute.fixed_filter_stats"),
        ("input.train_windows", "precompute.fft_stats"),
        ("loss.point_family", "scores.concat"),
        ("loss.shape_family", "scores.concat"),
        ("loss.patch_filter_family", "scores.concat"),
        ("loss.frequency_family", "scores.concat"),
        ("scores.concat", "corr.streaming"),
    ]
    for src, dst in semantic:
        if src in node_ids and dst in node_ids:
            edges.append({"from": src, "to": dst, "artifact": "semantic"})
    if "precompute.label_prototypes" in node_ids:
        edges.extend(
            [
                {"from": "label.views", "to": "precompute.label_prototypes", "artifact": "labels"},
                {"from": "precompute.label_prototypes", "to": "advanced.alignment_dp", "artifact": "proto[P,H]"},
                {"from": "precompute.label_prototypes", "to": "advanced.ot_sinkhorn", "artifact": "proto_embeddings[P,D]"},
                {"from": "advanced.quadratic_transform", "to": "scores.concat", "artifact": "advanced scores"},
                {"from": "advanced.cp_filterbank", "to": "scores.concat", "artifact": "advanced scores"},
                {"from": "advanced.alignment_dp", "to": "scores.concat", "artifact": "advanced scores"},
                {"from": "advanced.ot_sinkhorn", "to": "scores.concat", "artifact": "advanced scores"},
            ]
        )
    return edges


def build_graph(
    include_advanced: bool,
    orders: str,
    time_losses: str,
    freq_losses: str,
    loss_registry: str | Path | None = None,
) -> Dict[str, object]:
    registry = load_loss_registry(loss_registry)
    time_catalog = metric_names(registry, "time_metrics")
    freq_catalog = metric_names(registry, "frequency_metrics")
    adv_catalog = advanced_entries(registry)
    spaces = parse_order_list(orders)
    time_metrics = parse_csv_list(time_losses, time_catalog, time_catalog)
    freq_metrics = parse_csv_list(freq_losses, freq_catalog, freq_catalog)
    features = build_features(include_advanced, spaces, time_metrics, freq_metrics, adv_catalog)
    nodes = build_nodes(include_advanced, spaces, time_metrics, freq_metrics)
    return {
        "name": "multi_order_loss_algorithm_graph",
        "version": 1,
        "loss_registry": registry.get("_path"),
        "spaces": {
            "time_domain": spaces,
            "frequency": "freq(0)",
        },
        "selected_losses": {
            "time_domain": time_metrics,
            "frequency": freq_metrics,
        },
        "feature_count": len(features),
        "implemented_core_feature_count": len(time_feature_names(spaces, time_metrics)) + len(freq_feature_names(freq_metrics)),
        "feature_order": [asdict(f) for f in features],
        "nodes": [asdict(n) for n in nodes],
        "edges": build_edges(nodes),
        "correlation_rule": {
            "score_matrix": "S x M, streamed in chunks B x M",
            "moments": "sum[M] and outer[M,M] += score.T @ score",
            "corr": "cov_ij / sqrt(var_i * var_j)",
        },
        "gpu_contract": [
            "Do not materialize samples x windows x horizon.",
            "Reduce labels into moments/CDF/prototypes first.",
            "Score candidates in B x H or B x P x H' x H' chunks.",
            "Keep feature_order stable; correlation indices refer to feature_order[index].",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the multi-order loss algorithm graph JSON.")
    parser.add_argument("--include-advanced", action="store_true", help="Include SoftDTW/DILATE/DistDF/CP/QDF graph nodes and feature slots.")
    parser.add_argument("--orders", default="-1,0,1", help="Comma-separated integer orders, e.g. -1,0,1,2.")
    parser.add_argument("--time-losses", default="all", help="Comma-separated time-domain losses or 'all'.")
    parser.add_argument("--freq-losses", default="all", help="Comma-separated frequency losses or 'all'.")
    parser.add_argument("--loss-registry", type=Path, help="Optional loss registry JSON. Defaults to registries/loss_bank_core.json.")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    graph = build_graph(
        include_advanced=args.include_advanced,
        orders=args.orders,
        time_losses=args.time_losses,
        freq_losses=args.freq_losses,
        loss_registry=args.loss_registry,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "feature_count": graph["feature_count"], "nodes": len(graph["nodes"])}, indent=2))


if __name__ == "__main__":
    main()

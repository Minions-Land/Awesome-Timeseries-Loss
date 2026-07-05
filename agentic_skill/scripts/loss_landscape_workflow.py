#!/usr/bin/env python
"""End-to-end GPU loss-landscape workflow.

Given one or more ModernTSF dataset TOML files, this script:

1. builds train-only forecast windows variable-wise from the dataset file;
2. generates a dynamic algorithm graph from selected orders/losses;
3. runs the GPU loss-bank landscape scorer;
4. writes per-dataset reports under work_dirs/<dataset>/_landscape/<run_id>/.

The loss and order sets are hot-swappable through CLI arguments. The generated
DAG and the scorer use the same feature order, so correlation indices are stable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from loss_registry import load_loss_registry, preference as registry_preference

try:
    import tomllib
except Exception:  # pragma: no cover
    import tomli as tomllib  # type: ignore


COMMON8 = [
    "configs/datasets/etth1.toml",
    "configs/datasets/etth2.toml",
    "configs/datasets/ettm1.toml",
    "configs/datasets/ettm2.toml",
    "configs/datasets/weather.toml",
    "configs/datasets/solar.toml",
    "configs/datasets/traffic.toml",
    "configs/datasets/electricity.toml",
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


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def read_toml(path: Path) -> Dict[str, object]:
    with path.open("rb") as f:
        return tomllib.load(f)


def dataset_id(config_path: Path, cfg: Dict[str, object]) -> str:
    ds = cfg.get("dataset", {})
    if isinstance(ds, dict):
        name = str(ds.get("name") or config_path.stem)
        data_path = str(ds.get("data_path") or "")
        if name == "custom" and data_path:
            return Path(data_path).stem
        if name in {"ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "solar", "traffic", "electricity"}:
            return name
    return config_path.stem


def resolve_data_path(config_path: Path, cfg: Dict[str, object], data_root: Path | None) -> Path:
    ds = cfg.get("dataset", {})
    if not isinstance(ds, dict):
        raise ValueError(f"{config_path} has no [dataset] table")
    root_path = Path(str(ds.get("root_path", ".")))
    data_path = Path(str(ds.get("data_path", "")))
    if data_root is not None:
        candidate = data_root / data_path.name
        if candidate.exists():
            return candidate
        candidate = data_root / root_path.name / data_path.name
        if candidate.exists():
            return candidate
    base = config_path.parent
    path = (base / root_path / data_path).resolve()
    if path.exists():
        return path
    path = (repo_root() / root_path / data_path).resolve()
    return path


def split_ratio(cfg: Dict[str, object]) -> Tuple[float, float, float]:
    ds = cfg.get("dataset", {})
    params = ds.get("params", {}) if isinstance(ds, dict) else {}
    ratio = params.get("split_ratio", [0.7, 0.1, 0.2]) if isinstance(params, dict) else [0.7, 0.1, 0.2]
    vals = [float(x) for x in ratio]
    if len(vals) != 3:
        raise ValueError(f"split_ratio must have 3 values, got {ratio}")
    return vals[0], vals[1], vals[2]


def try_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def load_numeric_table(path: Path, max_rows: int | None = None) -> Tuple[np.ndarray, List[str]]:
    if not path.exists():
        raise FileNotFoundError(str(path))
    suffix = path.suffix.lower()
    if suffix == ".txt":
        arr = np.loadtxt(str(path), delimiter=",", dtype=np.float32, max_rows=max_rows)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr.astype(np.float32), [str(i) for i in range(arr.shape[1])]

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows: List[List[float]] = []
        for r_idx, row in enumerate(reader):
            if max_rows is not None and r_idx >= max_rows:
                break
            rows.append([try_float(x) for x in row])
    if not rows:
        raise ValueError(f"no rows in {path}")
    arr_all = np.asarray(rows, dtype=np.float32)
    finite_cols = np.isfinite(arr_all).sum(axis=0) > max(1, int(0.5 * arr_all.shape[0]))
    arr = arr_all[:, finite_cols]
    columns = [h for h, keep in zip(header, finite_cols.tolist()) if keep]
    if arr.size == 0:
        raise ValueError(f"no numeric columns found in {path}")
    col_means = np.nanmean(arr, axis=0)
    inds = np.where(~np.isfinite(arr))
    if inds[0].size:
        arr[inds] = np.take(col_means, inds[1])
    return arr.astype(np.float32), columns


def select_column_indices(columns: List[str], variables: str, max_variables: int | None) -> List[int]:
    if variables.strip():
        name_to_idx = {name: i for i, name in enumerate(columns)}
        idx = []
        for item in [x.strip() for x in variables.split(",") if x.strip()]:
            idx.append(name_to_idx[item] if item in name_to_idx else int(item))
    else:
        idx = list(range(len(columns)))
    if max_variables is not None:
        idx = idx[: int(max_variables)]
    return idx


def select_columns(arr: np.ndarray, columns: List[str], variables: str, max_variables: int | None) -> Tuple[np.ndarray, List[str]]:
    idx = select_column_indices(columns, variables, max_variables)
    return arr[:, idx], [columns[i] for i in idx]


def build_windows(
    values: np.ndarray,
    columns: List[str],
    train_ratio: float,
    seq_len: int,
    pred_len: int,
    max_windows: int | None,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = values.shape[0]
    train_len = int(n * train_ratio)
    if train_len < seq_len + pred_len:
        raise ValueError(f"train split too short: train_len={train_len}, seq_len={seq_len}, pred_len={pred_len}")
    train = values[:train_len]
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    scaled = (values - mean) / std
    total = train_len - seq_len - pred_len + 1
    if max_windows is not None and total > max_windows:
        rng = np.random.default_rng(seed)
        starts = np.sort(rng.choice(total, size=max_windows, replace=False))
    else:
        starts = np.arange(total, dtype=np.int64)
    y = np.empty((len(starts), pred_len, values.shape[1]), dtype=np.float32)
    anchor = np.empty((len(starts), values.shape[1]), dtype=np.float32)
    for out_i, start in enumerate(starts):
        anchor[out_i] = scaled[start + seq_len - 1]
        y[out_i] = scaled[start + seq_len : start + seq_len + pred_len]
    return y, anchor, np.asarray(columns), starts.astype(np.int64), np.stack([mean.squeeze(), std.squeeze()], axis=0)


def prepare_npz_from_values(
    did: str,
    config_path: Path,
    data_path: Path,
    ratio: Tuple[float, float, float],
    values: np.ndarray,
    columns: List[str],
    args: argparse.Namespace,
    out_dir: Path,
    suffix: str,
) -> Tuple[Path, Dict[str, object]]:
    y, anchor, columns_np, starts, scaler = build_windows(
        values=values,
        columns=columns,
        train_ratio=ratio[0],
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        max_windows=args.max_windows,
        seed=args.seed,
    )
    npz = out_dir / f"{did}_{suffix}_train_windows_s{args.seq_len}_p{args.pred_len}.npz"
    np.savez_compressed(
        npz,
        y=y,
        anchor=anchor,
        columns=columns_np,
        window_idx=starts,
        scaler=scaler.astype(np.float32),
    )
    meta = {
        "dataset": did,
        "config": str(config_path),
        "data_path": str(data_path),
        "raw_shape": [int(values.shape[0]), int(values.shape[1])],
        "window_shape": [int(y.shape[0]), int(y.shape[1]), int(y.shape[2])],
        "columns": columns,
        "split_ratio": ratio,
    }
    return npz, meta


def prepare_npz(config_path: Path, args: argparse.Namespace, out_dir: Path) -> Tuple[Path, Dict[str, object]]:
    cfg = read_toml(config_path)
    did = dataset_id(config_path, cfg)
    data_path = resolve_data_path(config_path, cfg, args.data_root)
    ratio = split_ratio(cfg)
    values, columns = load_numeric_table(data_path, max_rows=args.max_rows)
    values, columns = select_columns(values, columns, args.variables, args.max_variables)
    return prepare_npz_from_values(did, config_path, data_path, ratio, values, columns, args, out_dir, "all")


def run_cmd(cmd: Sequence[str], cwd: Path) -> None:
    proc = subprocess.run(list(cmd), cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError("command failed:\n{}\n{}".format(" ".join(cmd), proc.stdout))
    print(proc.stdout, end="")


def run_cmd_capture(cmd: Sequence[str], cwd: Path) -> str:
    proc = subprocess.run(list(cmd), cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError("command failed:\n{}\n{}".format(" ".join(cmd), proc.stdout))
    return proc.stdout


def detect_cuda_devices() -> List[str]:
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        count = int(proc.stdout.strip()) if proc.returncode == 0 else 0
    except Exception:
        count = 0
    return [f"cuda:{i}" for i in range(count)]


def resolve_devices(args: argparse.Namespace) -> List[str]:
    spec = str(args.devices or "").strip()
    if not spec:
        spec = "auto" if str(args.device).startswith("cuda") else str(args.device)
    if spec.lower() in {"auto", "all"}:
        devices = detect_cuda_devices()
        if devices:
            return devices
        return [args.device]
    devices = [x.strip() for x in spec.split(",") if x.strip()]
    return devices or [args.device]


def resolve_batch_jobs(args: argparse.Namespace, devices: Sequence[str]) -> int:
    if int(args.batch_jobs) > 0:
        return int(args.batch_jobs)
    if not devices:
        return 1
    return max(1, len(devices))


def preference_rank(name: str) -> int:
    try:
        return PREFERENCE.index(name)
    except ValueError:
        return len(PREFERENCE)


def feature_space(name: str) -> str:
    return "freq" if name.startswith("freq:") else name.split(":", 1)[0]


def finite_corr_array(block: Dict[str, object], feature_count: int) -> np.ndarray | None:
    corr = block.get("corr")
    if not isinstance(corr, list):
        return None
    arr = np.asarray(corr, dtype=np.float64)
    if arr.shape != (feature_count, feature_count):
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(arr, 1.0)
    return arr


def pairwise_rows(names: Sequence[str], corr: np.ndarray, selected: Sequence[str]) -> List[Dict[str, float | str]]:
    idx = {name: i for i, name in enumerate(names)}
    rows: List[Dict[str, float | str]] = []
    for i, a in enumerate(selected):
        ia = idx[a]
        for b in selected[i + 1 :]:
            ib = idx[b]
            value = float(corr[ia, ib])
            rows.append({"a": a, "b": b, "corr": value, "abs_corr": abs(value)})
    return rows


def dataset_recommendation(result: Dict[str, object], select_k: int, anchors: str) -> Dict[str, object]:
    variables = result.get("variables", {})
    if not isinstance(variables, dict) or not variables:
        return {}
    first_block = next(iter(variables.values()))
    if not isinstance(first_block, dict):
        return {}
    features = [str(x) for x in first_block.get("features", [])]
    if not features:
        return {}

    feature_count = len(features)
    feature_to_idx = {name: i for i, name in enumerate(features)}
    selected_counts: Counter[str] = Counter()
    corr_stack: List[np.ndarray] = []
    for block in variables.values():
        if not isinstance(block, dict):
            continue
        selected_counts.update(str(x) for x in block.get("selected_combo", []) if str(x) in feature_to_idx)
        arr = finite_corr_array(block, feature_count)
        if arr is not None:
            corr_stack.append(arr)

    if corr_stack:
        mean_corr = np.mean(np.stack(corr_stack, axis=0), axis=0)
    else:
        mean_corr = np.eye(feature_count, dtype=np.float64)
    np.fill_diagonal(mean_corr, 1.0)

    num_variables = max(1, len(variables))
    support = {name: float(selected_counts.get(name, 0) / num_variables) for name in features}
    anchor_list = [x.strip() for x in anchors.split(",") if x.strip()]
    selected = [name for name in anchor_list if name in feature_to_idx]
    if not selected:
        selected = [
            max(
                features,
                key=lambda name: (support[name], -preference_rank(name), name),
            )
        ]

    target_k = min(int(select_k), len(features))
    while len(selected) < target_k:
        best: Tuple[float, float, float, int, str] | None = None
        for name in features:
            if name in selected:
                continue
            i = feature_to_idx[name]
            chosen_idx = [feature_to_idx[x] for x in selected]
            abs_corr = np.abs(mean_corr[i, chosen_idx]) if chosen_idx else np.zeros(1, dtype=np.float64)
            max_abs = float(abs_corr.max()) if abs_corr.size else 0.0
            mean_abs = float(abs_corr.mean()) if abs_corr.size else 0.0
            orthogonal_score = 1.0 - max_abs
            score = (
                orthogonal_score + 0.25 * support[name],
                support[name],
                1.0 - mean_abs,
                -preference_rank(name),
                name,
            )
            if best is None or score > best:
                best = score
        if best is None:
            break
        selected.append(best[4])

    pairs = pairwise_rows(features, mean_corr, selected)
    main = "0:mse" if "0:mse" in selected else selected[0]
    weights = {name: (1.0 if name == main else 0.2) for name in selected}
    return {
        "method": "frequency_weighted_greedy_orthogonal_selection",
        "num_variables": int(len(variables)),
        "feature_count": int(feature_count),
        "selected_loss_set": selected,
        "default_stop_gradient_weights": weights,
        "support": {name: support[name] for name in selected},
        "feature_frequency_top20": selected_counts.most_common(20),
        "space_frequency": Counter(feature_space(name) for name in selected_counts.elements()).most_common(),
        "mean_pairwise_corr": pairs,
        "mean_abs_corr": float(np.mean([row["abs_corr"] for row in pairs])) if pairs else 0.0,
        "training_objective": "sum_i weight_i * L_i / stopgrad(EMA(abs(L_i)))",
    }


def write_summary(out_dir: Path, meta: Dict[str, object], result_path: Path, graph_path: Path) -> None:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    recommendation = result.get("dataset_recommendation", {})
    scheduler = result.get("multi_gpu_scheduler", {})
    lines = [
        f"# {meta['dataset']} Loss Landscape Workflow",
        "",
        "## Data",
        "",
        "```text",
        f"config: {meta['config']}",
        f"data_path: {meta['data_path']}",
        f"raw_shape: {meta['raw_shape']}",
        f"window_shape: {meta['window_shape']}",
        "```",
        "",
        "## GPU Run",
        "",
        "```text",
        f"device: {result.get('device')}",
        f"feature_count: {result.get('loss_bank', {}).get('feature_count')}",
        f"seconds: {result.get('timing_seconds', {}).get('total')}",
        "```",
        "",
        "## Scheduler",
        "",
        "```text",
        "devices: " + ", ".join(scheduler.get("devices", [])) if isinstance(scheduler, dict) else "devices: unknown",
        f"batch_jobs: {scheduler.get('batch_jobs') if isinstance(scheduler, dict) else 'unknown'}",
        f"variable_batch_size: {scheduler.get('variable_batch_size') if isinstance(scheduler, dict) else 'unknown'}",
        f"batch_count: {scheduler.get('batch_count') if isinstance(scheduler, dict) else 'unknown'}",
        "```",
        "",
        "## Dataset-Level Recommendation",
        "",
    ]
    if isinstance(recommendation, dict) and recommendation:
        lines.extend(
            [
                "```text",
                "selected_loss_set: " + ", ".join(recommendation.get("selected_loss_set", [])),
                f"mean_abs_corr: {recommendation.get('mean_abs_corr')}",
                f"objective: {recommendation.get('training_objective')}",
                "weights: " + json.dumps(recommendation.get("default_stop_gradient_weights", {}), sort_keys=True),
                "```",
                "",
            ]
        )
    else:
        lines.extend(["No dataset-level recommendation was generated.", ""])
    lines.extend(
        [
        "## Selected Losses",
        "",
        ]
    )
    for block in result.get("variables", {}).values():
        lines.append(f"- {block.get('name')}: {', '.join(block.get('selected_combo', []))}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- graph: `{graph_path.name}`",
            f"- result: `{result_path.name}`",
        ]
    )
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(config_path: Path, args: argparse.Namespace, run_root: Path) -> Dict[str, object]:
    cfg = read_toml(config_path)
    did = dataset_id(config_path, cfg)
    out_dir = run_root / did
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = resolve_data_path(config_path, cfg, args.data_root)
    ratio = split_ratio(cfg)
    values_all, columns_all = load_numeric_table(data_path, max_rows=args.max_rows)
    selected_idx = select_column_indices(columns_all, args.variables, args.max_variables)
    batch_size = max(1, int(args.variable_batch_size))
    devices = resolve_devices(args)
    batch_jobs = resolve_batch_jobs(args, devices)
    graph_path = out_dir / "loss_algorithm_graph.json"

    graph_cmd = [
        sys.executable,
        str(script_dir() / "loss_algorithm_graph.py"),
        f"--orders={args.orders}",
        f"--time-losses={args.time_losses}",
        f"--freq-losses={args.freq_losses}",
        "--out",
        str(graph_path),
    ]
    if args.include_advanced:
        graph_cmd.insert(2, "--include-advanced")
    if args.loss_registry:
        graph_cmd.extend(["--loss-registry", str(args.loss_registry)])
    run_cmd(graph_cmd, repo_root())

    merged: Dict[str, object] | None = None
    merged_variables: Dict[str, object] = {}
    batch_results: List[str] = []
    batch_logs: Dict[int, str] = {}
    meta_base = {
        "dataset": did,
        "config": str(config_path),
        "data_path": str(data_path),
        "raw_shape": [int(values_all.shape[0]), int(len(selected_idx))],
        "columns": [columns_all[i] for i in selected_idx],
        "split_ratio": ratio,
    }
    def run_batch(batch_id: int, start: int) -> Tuple[int, int, Path, str]:
        batch_idx = selected_idx[start : start + batch_size]
        batch_values = values_all[:, batch_idx]
        batch_columns = [columns_all[i] for i in batch_idx]
        batch_result_path = out_dir / f"loss_landscape_batch{batch_id:04d}.json"
        if not batch_result_path.exists():
            npz, _meta = prepare_npz_from_values(
                did=did,
                config_path=config_path,
                data_path=data_path,
                ratio=ratio,
                values=batch_values,
                columns=batch_columns,
                args=args,
                out_dir=out_dir,
                suffix=f"batch{batch_id:04d}",
            )
            landscape_cmd = [
                sys.executable,
                str(script_dir() / "torch_loss_bank_landscape.py"),
                "--npz",
                str(npz),
                "--samples",
                str(args.samples),
                "--chunk-size",
                str(args.chunk_size),
                "--bucket-count",
                str(args.bucket_count),
                f"--orders={args.orders}",
                f"--time-losses={args.time_losses}",
                f"--freq-losses={args.freq_losses}",
                "--algorithm-graph",
                str(graph_path),
                "--select-k",
                str(args.select_k),
                "--anchors",
                args.anchors,
                "--store-scores-limit",
                str(args.store_scores_limit),
                "--device",
                devices[batch_id % len(devices)],
                "--advanced-rank",
                str(args.advanced_rank),
                "--advanced-prototypes",
                str(args.advanced_prototypes),
                "--advanced-projections",
                str(args.advanced_projections),
                "--advanced-align-len",
                str(args.advanced_align_len),
                "--advanced-softmin-tau",
                str(args.advanced_softmin_tau),
                "--advanced-softdtw-gamma",
                str(args.advanced_softdtw_gamma),
                "--out",
                str(batch_result_path),
            ]
            if args.loss_registry:
                landscape_cmd.extend(["--loss-registry", str(args.loss_registry)])
            if args.advanced_exact_softdtw:
                landscape_cmd.append("--advanced-exact-softdtw")
            stdout = run_cmd_capture(landscape_cmd, repo_root())
            if not args.keep_windows:
                npz.unlink(missing_ok=True)
        else:
            stdout = json.dumps(
                {
                    "skip_existing_batch": str(batch_result_path),
                    "assigned_device": devices[batch_id % len(devices)],
                },
                indent=2,
            ) + "\n"
        return batch_id, start, batch_result_path, stdout

    batch_starts = list(enumerate(range(0, len(selected_idx), batch_size)))
    if batch_jobs > 1 and len(batch_starts) > 1:
        print(
            json.dumps(
                {
                    "multi_gpu_scheduler": {
                        "devices": devices,
                        "batch_jobs": batch_jobs,
                        "variable_batch_size": batch_size,
                        "batches": len(batch_starts),
                    }
                },
                indent=2,
            )
        )
        with ThreadPoolExecutor(max_workers=batch_jobs) as pool:
            futures = [pool.submit(run_batch, batch_id, start) for batch_id, start in batch_starts]
            completed = []
            for future in as_completed(futures):
                completed.append(future.result())
        completed.sort(key=lambda row: row[0])
    else:
        completed = [run_batch(batch_id, start) for batch_id, start in batch_starts]

    for batch_id, start, batch_result_path, stdout in completed:
        batch_logs[batch_id] = stdout
        print(stdout, end="")
        batch_data = json.loads(batch_result_path.read_text(encoding="utf-8"))
        batch_variables = dict(batch_data.get("variables", {}))
        if merged is None:
            merged = batch_data
            merged["variables"] = {}
        offset = start
        for local_key, block in batch_variables.items():
            global_key = str(offset + int(local_key))
            merged_variables[global_key] = block
        batch_results.append(str(batch_result_path))

    assert merged is not None
    merged["shape"]["num_variables"] = len(selected_idx)
    merged["variables"] = merged_variables
    merged["batch_results"] = batch_results
    merged["multi_gpu_scheduler"] = {
        "devices": devices,
        "batch_jobs": batch_jobs,
        "variable_batch_size": batch_size,
        "batch_count": len(batch_results),
    }
    merged["dataset_recommendation"] = dataset_recommendation(merged, args.select_k, args.anchors)
    result_path = out_dir / "loss_landscape.json"
    result_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    meta_summary = dict(meta_base)
    meta_summary["window_shape"] = [
        int(merged.get("shape", {}).get("num_windows", 0)),
        int(args.pred_len),
        int(len(selected_idx)),
    ]
    write_summary(out_dir, meta_summary, result_path, graph_path)
    return {"dataset": did, "out_dir": str(out_dir), "result": str(result_path), "graph": str(graph_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the end-to-end GPU loss-landscape workflow.")
    parser.add_argument("--dataset-config", action="append", type=Path, help="Dataset TOML. Can be repeated.")
    parser.add_argument("--common8", action="store_true", help="Run the 8 common long-term forecasting datasets.")
    parser.add_argument("--data-root", type=Path, help="Optional directory that contains dataset files.")
    parser.add_argument("--run-id", default="", help="Output run id. Defaults to timestamp.")
    parser.add_argument("--seq-len", type=int, default=336)
    parser.add_argument("--pred-len", type=int, default=192)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--max-variables", type=int)
    parser.add_argument("--variable-batch-size", type=int, default=64)
    parser.add_argument("--keep-windows", action="store_true", help="Keep intermediate train-window NPZ files.")
    parser.add_argument("--variables", default="", help="Optional comma-separated variable names or indices.")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--bucket-count", type=int, default=11)
    parser.add_argument("--orders", default="-1,0,1")
    parser.add_argument("--time-losses", default="all")
    parser.add_argument("--freq-losses", default="all")
    parser.add_argument("--include-advanced", action="store_true")
    parser.add_argument("--loss-registry", type=Path, help="Optional loss registry JSON.")
    parser.add_argument("--advanced-rank", type=int, default=8)
    parser.add_argument("--advanced-prototypes", type=int, default=8)
    parser.add_argument("--advanced-projections", type=int, default=16)
    parser.add_argument("--advanced-align-len", type=int, default=32)
    parser.add_argument("--advanced-softmin-tau", type=float, default=0.05)
    parser.add_argument("--advanced-softdtw-gamma", type=float, default=0.10)
    parser.add_argument("--advanced-exact-softdtw", action="store_true")
    parser.add_argument("--select-k", type=int, default=8)
    parser.add_argument("--anchors", default="0:mse,1:mse,freq:low_mse")
    parser.add_argument("--store-scores-limit", type=int, default=500000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--devices", default="auto", help="Comma-separated devices for variable-batch workers, or auto/all.")
    parser.add_argument("--batch-jobs", type=int, default=0, help="Concurrent variable-batch scorer processes. Default: number of resolved devices.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out-root", type=Path, default=Path("work_dirs/_loss_landscape_workflow"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    global PREFERENCE
    PREFERENCE = registry_preference(load_loss_registry(args.loss_registry), PREFERENCE)
    configs: List[Path] = []
    if args.common8:
        configs.extend(Path(x) for x in COMMON8)
    if args.dataset_config:
        configs.extend(args.dataset_config)
    if not configs:
        raise SystemExit("provide --dataset-config or --common8")
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    run_root = args.out_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    for cfg in configs:
        try:
            results.append(run_one(cfg, args, run_root))
        except Exception as exc:
            failures.append({"config": str(cfg), "error": str(exc)})
            print(json.dumps({"config": str(cfg), "error": str(exc)}, indent=2), file=sys.stderr)
    summary = {"run_root": str(run_root), "results": results, "failures": failures}
    (run_root / "workflow_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

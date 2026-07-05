#!/usr/bin/env python
"""Refresh dataset-level recommendations for existing loss_landscape.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loss_landscape_workflow import dataset_recommendation, write_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh dataset-level recommendations without rerunning GPU scoring.")
    parser.add_argument("results", nargs="+", type=Path, help="Existing loss_landscape.json files.")
    parser.add_argument("--select-k", type=int, default=8)
    parser.add_argument("--anchors", default="0:mse,1:mse,freq:low_mse")
    parser.add_argument("--devices", default="", help="Optional device list to record in multi_gpu_scheduler.")
    parser.add_argument("--batch-jobs", type=int, default=0)
    parser.add_argument("--variable-batch-size", type=int, default=0)
    parser.add_argument("--rewrite-summary", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = []
    for path in args.results:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["dataset_recommendation"] = dataset_recommendation(data, args.select_k, args.anchors)
        if args.devices:
            devices = [x.strip() for x in args.devices.split(",") if x.strip()]
            data["multi_gpu_scheduler"] = {
                "devices": devices,
                "batch_jobs": int(args.batch_jobs) if args.batch_jobs else len(devices),
                "variable_batch_size": int(args.variable_batch_size) if args.variable_batch_size else None,
                "batch_count": len(data.get("batch_results", [])),
            }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        if args.rewrite_summary:
            out_dir = path.parent
            graph_path = out_dir / "loss_algorithm_graph.json"
            meta = {
                "dataset": out_dir.name,
                "config": "unknown",
                "data_path": "unknown",
                "raw_shape": "unknown",
                "window_shape": [
                    data.get("shape", {}).get("num_windows"),
                    data.get("shape", {}).get("pred_len"),
                    data.get("shape", {}).get("num_variables"),
                ],
            }
            write_summary(out_dir, meta, path, graph_path)

        rows.append(
            {
                "result": str(path),
                "variables": len(data.get("variables", {})),
                "feature_count": data.get("loss_bank", {}).get("feature_count"),
                "selected_loss_set": data.get("dataset_recommendation", {}).get("selected_loss_set", []),
            }
        )
    print(json.dumps({"refreshed": rows}, indent=2))


if __name__ == "__main__":
    main()


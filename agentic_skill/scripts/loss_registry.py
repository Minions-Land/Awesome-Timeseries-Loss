"""Loss registry helpers for the multi-order loss-landscape workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence


DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "registries" / "loss_bank_core.json"


def load_loss_registry(path: str | Path | None = None) -> Dict[str, object]:
    registry_path = Path(path) if path else DEFAULT_REGISTRY
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    _validate_unique(data, "time_metrics")
    _validate_unique(data, "frequency_metrics")
    _validate_unique(data, "advanced_features")
    data["_path"] = str(registry_path)
    return data


def _validate_unique(registry: Dict[str, object], key: str) -> None:
    rows = registry.get(key, [])
    if not isinstance(rows, list):
        raise ValueError(f"loss registry field {key!r} must be a list")
    names = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("name"):
            raise ValueError(f"loss registry field {key!r} contains an invalid row: {row!r}")
        names.append(str(row["name"]))
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate loss registry names in {key}: {duplicates}")


def metric_names(registry: Dict[str, object], key: str, implemented_only: bool = True) -> List[str]:
    rows = registry.get(key, [])
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if implemented_only and not bool(row.get("implemented", False)):
            continue
        out.append(str(row["name"]))
    return out


def advanced_entries(registry: Dict[str, object]) -> List[Dict[str, object]]:
    return [row for row in registry.get("advanced_features", []) if isinstance(row, dict)]


def preference(registry: Dict[str, object], fallback: Sequence[str] | None = None) -> List[str]:
    rows = registry.get("preference", [])
    if isinstance(rows, list) and rows:
        return [str(x) for x in rows]
    return list(fallback or [])


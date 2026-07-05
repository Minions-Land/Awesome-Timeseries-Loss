"""Console entry points that delegate to the standalone workflow scripts."""

from __future__ import annotations

import runpy
from pathlib import Path


def _repo_root() -> Path:
    """Resolve the repository root for editable/source checkouts."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "agentic_skill" / "scripts"
        if candidate.exists():
            return parent
    return here.parents[2]


ROOT = _repo_root()
SCRIPTS = ROOT / "agentic_skill" / "scripts"


def _run(script_name: str) -> None:
    runpy.run_path(str(SCRIPTS / script_name), run_name="__main__")


def graph() -> None:
    _run("loss_algorithm_graph.py")


def loss_bank() -> None:
    _run("torch_loss_bank_landscape.py")


def workflow() -> None:
    _run("loss_landscape_workflow.py")


def refresh() -> None:
    _run("refresh_landscape_recommendations.py")


# Contributing

Contributions should preserve the registry -> DAG -> scorer contract.

When adding a loss:

1. Add a row to `agentic_skill/registries/loss_bank_core.json`.
2. Implement the shared computation in `agentic_skill/scripts/torch_loss_bank_landscape.py`.
3. Regenerate the graph with `agentic_skill/scripts/loss_algorithm_graph.py`.
4. Run a small NPZ smoke test.
5. Document the loss family in `docs/loss-catalog.md` or the full reference file.

Prefer shared DAG intermediates over one-off per-loss computation.

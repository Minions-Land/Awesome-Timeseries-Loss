"""Create a tiny NPZ file for smoke-testing the loss-landscape scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    windows = 256
    horizon = 48
    variables = 4
    t = np.linspace(0.0, 6.0 * np.pi, horizon, dtype=np.float32)
    base = np.stack(
        [
            np.sin(t),
            np.cos(t * 0.5),
            np.sin(t * 1.5 + 0.4),
            np.cos(t * 2.0 - 0.2),
        ],
        axis=-1,
    )
    y = base[None, :, :] + 0.05 * rng.standard_normal((windows, horizon, variables))
    anchor = y[:, 0, :] + 0.01 * rng.standard_normal((windows, variables))
    out = Path("examples/tiny_train_windows.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, y=y.astype(np.float32), anchor=anchor.astype(np.float32))
    print(out)


if __name__ == "__main__":
    main()


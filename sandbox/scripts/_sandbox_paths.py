from __future__ import annotations

from pathlib import Path

SANDBOX_ROOT = Path(__file__).resolve().parents[1]
SPIKEGPT_ROOT = SANDBOX_ROOT / "SpikeGPT"
WEIGHTS_DIR = SANDBOX_ROOT / "weights"
CONFIGS_DIR = SANDBOX_ROOT / "configs"
LOGS_DIR = SANDBOX_ROOT / "logs"


def ensure_spikegpt_on_path() -> None:
    import sys

    root = str(SPIKEGPT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)

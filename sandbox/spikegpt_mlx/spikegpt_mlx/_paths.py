from __future__ import annotations

from pathlib import Path

MLX_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_ROOT = MLX_ROOT.parent
SPIKEGPT_ROOT = SANDBOX_ROOT / "SpikeGPT"
WEIGHTS_DIR = SANDBOX_ROOT / "weights"
CONFIGS_DIR = MLX_ROOT / "configs"
LOGS_DIR = MLX_ROOT / "logs"

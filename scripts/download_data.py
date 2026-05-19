#!/usr/bin/env python3
"""Wrapper tương thích — dùng spike-llm data fetch thay thế."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike_llm.cli import main  # noqa: E402

if __name__ == "__main__":
    # Map --profile poc → --config configs/data/poc.yaml
    if len(sys.argv) >= 2 and sys.argv[1] == "--profile":
        profile = sys.argv[2] if len(sys.argv) > 2 else "poc"
        rest = sys.argv[3:]
        sys.argv = [sys.argv[0], "data", "fetch", "--config", f"configs/data/{profile}.yaml", *rest]
    elif "data" not in sys.argv:
        sys.argv = [sys.argv[0], "data", "fetch", *sys.argv[1:]]
    raise SystemExit(main())

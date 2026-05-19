#!/usr/bin/env python3
"""Tải SpikeGPT-216M.pth từ Hugging Face."""

from __future__ import annotations

import sys
from pathlib import Path

from _sandbox_paths import SANDBOX_ROOT, WEIGHTS_DIR

REPO_ID = "ridger/SpikeGPT-OpenWebText-216M"
FILENAME = "SpikeGPT-216M.pth"


def main() -> int:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("pip install huggingface_hub", file=sys.stderr)
        return 1

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = WEIGHTS_DIR / FILENAME
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"✓ Đã có weights: {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
        return 0

    print(f"Đang tải {REPO_ID}/{FILENAME} ...")
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=str(WEIGHTS_DIR),
        local_dir_use_symlinks=False,
    )
    print(f"✓ Lưu tại: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

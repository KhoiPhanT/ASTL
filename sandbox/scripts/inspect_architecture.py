#!/usr/bin/env python3
"""Phân tích keys và kích thước checkpoint SpikeGPT."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from _sandbox_paths import CONFIGS_DIR, SANDBOX_ROOT, WEIGHTS_DIR


def load_config(name: str) -> dict:
    path = CONFIGS_DIR / name if not name.endswith(".yaml") else Path(name)
    if not path.is_absolute():
        path = CONFIGS_DIR / Path(name).name
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def analyze_checkpoint(weights_path: Path) -> None:
    print(f"\n=== Checkpoint: {weights_path} ===")
    if not weights_path.exists():
        print("  (chưa tồn tại — chạy download_weights.py)")
        return

    try:
        w = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        w = torch.load(weights_path, map_location="cpu")
    total = sum(t.numel() for t in w.values())
    print(f"  Tensors: {len(w):,} | Params: {total:,} (~{total/1e6:.1f}M)")

    block_ids = set()
    prefixes = defaultdict(int)
    for k in w:
        m = re.match(r"blocks\.(\d+)\.", k)
        if m:
            block_ids.add(int(m.group(1)))
        top = k.split(".")[0]
        prefixes[top] += 1

    if block_ids:
        print(f"  Block indices: {min(block_ids)} .. {max(block_ids)} ({len(block_ids)} layers)")
    print("  Top-level key groups:")
    for p, c in sorted(prefixes.items()):
        print(f"    {p}: {c}")

    sample = [k for k in sorted(w) if k.startswith("blocks.0.")][:8]
    if sample:
        print("  Sample blocks.0.*:")
        for k in sample:
            print(f"    {k}: {tuple(w[k].shape)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline_18l.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    print(f"Sandbox: {SANDBOX_ROOT}")
    print(f"Config: n_layer={cfg['n_layer']}, n_embd={cfg['n_embd']}, ctx_len={cfg['ctx_len']}")

    w18 = WEIGHTS_DIR / "SpikeGPT-216M.pth"
    w6 = WEIGHTS_DIR / "SpikeGPT-216M-L6-pruned.pth"
    analyze_checkpoint(w18)
    analyze_checkpoint(w6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Cắt checkpoint 18 lớp → 6 lớp bằng uniform layer map (không train)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from _sandbox_paths import CONFIGS_DIR, WEIGHTS_DIR


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def prune_state_dict(state_dict: dict, src_layers: list[int]) -> dict:
    n_dst = len(src_layers)
    new_sd: dict = {}

    for key, tensor in state_dict.items():
        if not key.startswith("blocks."):
            new_sd[key] = tensor.clone()
            continue

    for dst, src in enumerate(src_layers):
        prefix_src = f"blocks.{src}."
        prefix_dst = f"blocks.{dst}."
        for key, tensor in state_dict.items():
            if key.startswith(prefix_src):
                new_key = prefix_dst + key[len(prefix_src) :]
                new_sd[new_key] = tensor.clone()

    # sanity: expected block count
    block_ids = {int(k.split(".")[1]) for k in new_sd if k.startswith("blocks.")}
    if block_ids != set(range(n_dst)):
        raise RuntimeError(f"Block indices sau prune không liên tục: {sorted(block_ids)}")

    return new_sd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(WEIGHTS_DIR / "SpikeGPT-216M.pth"))
    parser.add_argument("--dst", default=str(WEIGHTS_DIR / "SpikeGPT-216M-L6-pruned.pth"))
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=None,
        help="Chỉ số layer nguồn (mặc định đọc từ pruned_6l.yaml)",
    )
    args = parser.parse_args()

    cfg = load_yaml(CONFIGS_DIR / "pruned_6l.yaml")
    src_layers = args.layers or cfg.get("source_layers", [0, 3, 6, 9, 12, 15])

    src_path = Path(args.src)
    dst_path = Path(args.dst)
    if not src_path.exists():
        print(f"Thiếu checkpoint nguồn: {src_path}")
        return 1

    print(f"Nguồn: {src_path}")
    print(f"Map {len(src_layers)} layers: {src_layers}")
    try:
        state = torch.load(src_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(src_path, map_location="cpu")
    pruned = prune_state_dict(state, src_layers)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pruned, dst_path)
    n_params = sum(t.numel() for t in pruned.values())
    print(f"✓ Lưu {dst_path} ({len(pruned)} tensors, ~{n_params/1e6:.1f}M params)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

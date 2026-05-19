#!/usr/bin/env python3
"""Convert SpikeGPT .pth state_dict → .safetensors / .npz (giữ nguyên key)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SANDBOX_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spikegpt_mlx._paths import WEIGHTS_DIR  # noqa: E402
from spikegpt_mlx.weights import load_torch_state_dict, refine_weights  # noqa: E402


def save_safetensors(weights: dict[str, np.ndarray], path: Path) -> None:
    from safetensors.numpy import save_file

    save_file(weights, str(path))


def save_npz(weights: dict[str, np.ndarray], path: Path) -> None:
    np.savez(str(path), **weights)


def build_manifest(weights: dict[str, np.ndarray]) -> dict:
    entries = []
    total = 0
    for key in sorted(weights.keys()):
        arr = weights[key]
        n = int(arr.size)
        total += n
        entries.append(
            {
                "key": key,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "numel": n,
            }
        )
    block_ids = sorted(
        {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
    )
    return {
        "num_tensors": len(entries),
        "total_numel": total,
        "block_indices": block_ids,
        "n_layer": len(block_ids),
        "tensors": entries,
    }


def verify_roundtrip(
    original: dict[str, torch.Tensor],
    exported: dict[str, np.ndarray],
) -> float:
    max_diff = 0.0
    for key, ten in original.items():
        a = ten.float().cpu().numpy()
        b = exported[key]
        diff = float(np.max(np.abs(a - b)))
        max_diff = max(max_diff, diff)
    return max_diff


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=WEIGHTS_DIR / "SpikeGPT-216M.pth",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Mặc định: cùng stem với --format",
    )
    parser.add_argument(
        "--format",
        choices=("safetensors", "npz"),
        default="safetensors",
    )
    parser.add_argument(
        "--apply-rwkv-refine",
        action="store_true",
        help="Lưu tensor đã refine (time_decay, rescale). Mặc định: thô như .pth",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    src = args.src.resolve()
    if not src.exists():
        print(f"✗ Không tìm thấy: {src}")
        return 1

    raw = load_torch_state_dict(src)
    if args.apply_rwkv_refine:
        refined = refine_weights(raw, float_mode="fp32", rwkv_rescale_layer=6)
        export_src = refined
    else:
        export_src = {k: v.float() for k, v in raw.items()}

    numpy_weights: dict[str, np.ndarray] = {
        k: v.detach().cpu().numpy().astype(np.float32) for k, v in export_src.items()
    }

    dst = args.dst
    if dst is None:
        suffix = ".safetensors" if args.format == "safetensors" else ".npz"
        dst = src.with_suffix(suffix)
    dst = dst.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "safetensors":
        save_safetensors(numpy_weights, dst)
    else:
        save_npz(numpy_weights, dst)

    manifest_path = dst.with_suffix(".weights_manifest.json")
    manifest = build_manifest(numpy_weights)
    manifest["source"] = str(src)
    manifest["destination"] = str(dst)
    manifest["apply_rwkv_refine"] = args.apply_rwkv_refine
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"✓ Đã lưu {len(numpy_weights)} tensors → {dst}")
    print(f"✓ Manifest → {manifest_path}")
    print(f"  n_layer={manifest['n_layer']} | total_numel={manifest['total_numel']:,}")

    if args.verify:
        roundtrip = {k: numpy_weights[k] for k in raw.keys()}
        if args.apply_rwkv_refine:
            ref = {k: export_src[k].detach().cpu().numpy() for k in export_src}
        else:
            ref = {k: raw[k].float().cpu().numpy() for k in raw}
        max_diff = max(float(np.max(np.abs(ref[k] - roundtrip[k]))) for k in ref)
        print(f"  verify max_abs_diff={max_diff:.3e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

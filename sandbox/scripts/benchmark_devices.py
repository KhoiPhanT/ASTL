#!/usr/bin/env python3
"""So sánh CPU vs MPS cho smoke_generate (cùng prompt, fp32)."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import yaml

from _sandbox_paths import CONFIGS_DIR, LOGS_DIR, SANDBOX_ROOT
from smoke_generate import load_config, run_generation


def _mps_ready() -> tuple[bool, str]:
    if not torch.backends.mps.is_available():
        return False, "MPS không khả dụng trên máy này"
    if not getattr(torch.backends.mps, "is_built", lambda: True)():
        return False, "PyTorch không build MPS"
    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="baseline_18l.yaml")
    parser.add_argument("--tokens", type=int, default=40)
    args = parser.parse_args()

    base = load_config(CONFIGS_DIR / args.base_config.removeprefix("configs/"))
    gen = base.get("generation", {})
    gen["length_per_trial"] = args.tokens

    results: list[str] = []
    results.append(f"# Benchmark SpikeGPT ({base.get('name', '?')})")
    results.append(f"PyTorch {torch.__version__} | tokens={args.tokens}")
    results.append("")

    devices = ["cpu"]
    ok, msg = _mps_ready()
    if ok:
        devices.append("mps")
    else:
        results.append(f"MPS bỏ qua: {msg}")
        results.append("")

    outputs: dict[str, str] = {}
    timings: dict[str, tuple[float, float, float]] = {}

    for dev in devices:
        cfg = copy.deepcopy(base)
        cfg["name"] = f"{base.get('name', 'run')}_{dev}"
        cfg["run_device"] = dev
        cfg["float_mode"] = "fp32"
        cfg["generation"] = copy.deepcopy(gen)
        log_path = LOGS_DIR / f"benchmark_{dev}.txt"
        print(f"\n{'='*60}\nDevice: {dev}\n{'='*60}")
        t0 = time.perf_counter()
        try:
            text = run_generation(cfg, log_path=log_path)
            wall = time.perf_counter() - t0
            log_text = log_path.read_text(encoding="utf-8")
            outputs[dev] = text
            for line in log_text.splitlines():
                if line.startswith("preprocess:"):
                    parts = line.replace("preprocess:", "").split("|")
                    pre = float(parts[0].strip().rstrip("s"))
                    gen_s = float(parts[1].split(":")[1].strip().rstrip("s"))
                    tot = float(parts[2].split(":")[1].strip().rstrip("s"))
                    timings[dev] = (pre, gen_s, tot)
                    break
            else:
                timings[dev] = (0.0, 0.0, wall)
            results.append(f"## {dev.upper()} — OK ({wall:.2f}s wall)")
            results.append(f"- Log: `{log_path.relative_to(SANDBOX_ROOT)}`")
            if dev in timings:
                pre, g, tot = timings[dev]
                results.append(f"- preprocess: {pre:.2f}s | generate: {g:.2f}s | total: {tot:.2f}s")
        except Exception as e:
            results.append(f"## {dev.upper()} — FAILED")
            results.append(f"- Lỗi: `{e}`")
            print(f"✗ {dev}: {e}", file=sys.stderr)
        results.append("")

    if "cpu" in outputs and "mps" in outputs:
        same = outputs["cpu"] == outputs["mps"]
        results.append("## So sánh output CPU vs MPS")
        results.append(f"- Text giống hệt: **{'có' if same else 'không'}**")
        if not same:
            results.append("- Gợi ý: lệch số MPS hoặc thứ tự sampling; xem log từng device.")
        if "cpu" in timings and "mps" in timings:
            _, g_cpu, t_cpu = timings["cpu"]
            _, g_mps, t_mps = timings["mps"]
            if g_mps > 0:
                speedup = g_cpu / g_mps
                results.append(f"- Tốc độ generate: MPS/CPU = {speedup:.2f}x ({'nhanh hơn' if speedup > 1 else 'chậm hơn'})")

    out_path = LOGS_DIR / "benchmark_cpu_vs_mps.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(results) + "\n", encoding="utf-8")
    print(f"\n✓ Báo cáo: {out_path}")
    return 0 if all(d in outputs or d == "mps" for d in devices) else 1


if __name__ == "__main__":
    raise SystemExit(main())

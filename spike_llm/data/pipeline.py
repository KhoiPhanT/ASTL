from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from spike_llm.data.downloaders.registry import run_source
from spike_llm.data.manifest import append_run, default_manifest_path
from spike_llm.paths import RAW, ROOT


def load_data_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_fetch_config(
    config_path: Path,
    *,
    only: list[str] | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    cfg = load_data_config(config_path)
    profile = cfg.get("name", config_path.stem)
    sources = cfg.get("sources") or []

    if profile == "scale" or not sources:
        _print_scale_instructions()
        return []

    only_set = set(only) if only else None
    RAW.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for src in sources:
        sid = src.get("id", "?")
        if not src.get("enabled", True):
            print(f"⊘ Bỏ qua {sid} (enabled: false)")
            continue
        if only_set and sid not in only_set:
            continue

        print(f"→ [{sid}] kind={src['kind']}")
        if dry_run:
            print(f"   (dry-run) sẽ ghi vào {RAW}")
            continue

        result = run_source(src, RAW)
        entry = result.to_manifest_entry(ROOT)
        for k, v in result.counts.items():
            print(f"   {k}: {v:,}")
        for p in entry["paths"]:
            print(f"   → {p}")
        entries.append(entry)

    if entries and not dry_run:
        append_run(
            default_manifest_path(),
            profile=profile,
            config_path=str(config_path.relative_to(ROOT)),
            entries=entries,
        )
        print(f"\n✓ Manifest: {default_manifest_path()}")

    return entries


def _print_scale_instructions() -> None:
    print(
        """
Scale corpus — tải thủ công hoặc job riêng (không qua profile rỗng):

  SlimPajama:  https://huggingface.co/datasets/cerebras/SlimPajama-627B
  FineWeb:     https://huggingface.co/datasets/HuggingFaceFW/fineweb

  huggingface-cli download cerebras/SlimPajama-627B --local-dir data/raw/slim_pajama

Sau khi tải, chuẩn hóa sang JSONL schema v1 (xem docs/data_pipeline.md).
"""
    )

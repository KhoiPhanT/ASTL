from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spike_llm.data.schema import ENCODED_SCHEMA_VERSION, SCHEMA_VERSION
from spike_llm.paths import ENCODED, RAW, TOKENIZED


def _check_raw_row(row: dict, path: Path, lineno: int, errors: list[str]) -> None:
    for key in ("schema_version", "id", "source", "text"):
        if key not in row:
            errors.append(f"{path}:{lineno} thiếu field '{key}'")
    if row.get("schema_version") and row["schema_version"] != SCHEMA_VERSION:
        errors.append(f"{path}:{lineno} schema_version={row['schema_version']!r}")
    if not str(row.get("text", "")).strip():
        errors.append(f"{path}:{lineno} text rỗng")
    if row.get("source") in (None, "", "unknown"):
        errors.append(f"{path}:{lineno} source không hợp lệ: {row.get('source')!r}")


def verify_raw_tree(raw_dir: Path | None = None) -> int:
    raw_dir = raw_dir or RAW
    errors: list[str] = []
    stats = {"files": 0, "lines": 0, "bytes": 0}

    for path in sorted(raw_dir.rglob("*.jsonl")):
        stats["files"] += 1
        stats["bytes"] += path.stat().st_size
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                stats["lines"] += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"{path}:{lineno} JSON invalid: {e}")
                    continue
                _check_raw_row(row, path, lineno, errors)

    print(f"[raw] {stats['files']} files, {stats['lines']:,} lines, {stats['bytes'] / 1e6:.1f} MB")
    return _report(errors, "raw")


def verify_tokenized_tree(tokenized_dir: Path | None = None) -> int:
    tokenized_dir = tokenized_dir or TOKENIZED
    errors: list[str] = []
    stats = {"files": 0, "lines": 0}

    for path in sorted(tokenized_dir.rglob("*.jsonl")):
        if path.name == "manifest.json":
            continue
        stats["files"] += 1
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                stats["lines"] += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"{path}:{lineno} JSON invalid: {e}")
                    continue
                if "token_ids" not in row or not row["token_ids"]:
                    errors.append(f"{path}:{lineno} thiếu token_ids")
                if row.get("schema_version") and row["schema_version"] != SCHEMA_VERSION:
                    errors.append(f"{path}:{lineno} schema_version={row['schema_version']!r}")

    print(f"[tokenized] {stats['files']} files, {stats['lines']:,} lines")
    return _report(errors, "tokenized")


def verify_encoded_tree(encoded_dir: Path | None = None, *, require_labels_for_sst2: bool = True) -> int:
    encoded_dir = encoded_dir or ENCODED
    errors: list[str] = []
    stats = {"datasets": 0, "shards": 0, "docs": 0, "legacy_docs": 0}

    for index_path in sorted(encoded_dir.rglob("index.json")):
        stats["datasets"] += 1
        out_dir = index_path.parent
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index.get("schema_version") != ENCODED_SCHEMA_VERSION:
            errors.append(f"{index_path}: schema_version expected {ENCODED_SCHEMA_VERSION}")

        shard_dir = out_dir / "shards"
        shards = sorted(shard_dir.glob("shard_*.npz")) if shard_dir.is_dir() else []
        stats["shards"] += len(shards)
        stats["docs"] += int(index.get("num_docs", 0))

        is_sst2_labeled = "sst2" in out_dir.parts and out_dir.name in ("train", "validation")
        for shard_path in shards[:3]:
            data = np.load(shard_path, allow_pickle=True)
            for key in ("spikes", "token_ids", "seq_lengths", "labels", "doc_ids"):
                if key not in data:
                    errors.append(f"{shard_path}: thiếu key '{key}'")
            if "spikes" in data:
                n, t, l = data["spikes"].shape
                if data["seq_lengths"].shape[0] != n:
                    errors.append(f"{shard_path}: seq_lengths shape mismatch")

        if is_sst2_labeled and require_labels_for_sst2 and shards:
            sample = np.load(shards[0], allow_pickle=True)
            labels = sample["labels"]
            if (labels < 0).all():
                errors.append(f"{out_dir}: SST-2 {out_dir.name} shard không có label hợp lệ")

        legacy = list(out_dir.glob("doc_*.npz"))
        stats["legacy_docs"] += len(legacy)
        if legacy:
            errors.append(f"{out_dir}: còn {len(legacy)} file legacy doc_*.npz (chạy lại encode)")

    print(
        f"[encoded] {stats['datasets']} datasets, {stats['shards']} shards, "
        f"{stats['docs']:,} docs, legacy={stats['legacy_docs']}"
    )
    return _report(errors, "encoded")


def verify_all() -> int:
    code = 0
    code |= verify_raw_tree()
    code |= verify_tokenized_tree()
    code |= verify_encoded_tree()
    if code == 0:
        print("\n✓ Tất cả stage pass")
    return code


def _report(errors: list[str], stage: str) -> int:
    if errors:
        print(f"\n✗ [{stage}] {len(errors)} lỗi:")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... và {len(errors) - 20} lỗi nữa")
        return 1
    print(f"✓ [{stage}] OK")
    return 0

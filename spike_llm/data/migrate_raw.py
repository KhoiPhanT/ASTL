from __future__ import annotations

import json
import re
from pathlib import Path

from spike_llm.data.schema import SCHEMA_VERSION, RawDocument, make_id
from spike_llm.paths import RAW, ROOT

_SOURCE_BY_DIR = {
    "sst2": "stanfordnlp/sst2",
    "wikipedia": "wikimedia/wikipedia",
    "gutenberg": "sedthh/gutenberg_english",
    "fineweb_edu": "HuggingFaceFW/fineweb-edu",
}

_SPLIT_FROM_STEM = re.compile(r"^(train|validation|test|dev)$")


def _infer_source(path: Path) -> str:
    for part in path.parts:
        if part in _SOURCE_BY_DIR:
            return _SOURCE_BY_DIR[part]
    return "unknown"


def _infer_split(path: Path) -> str | None:
    stem = path.stem
    if _SPLIT_FROM_STEM.match(stem):
        return stem if stem != "dev" else "validation"
    if stem.startswith("sample_"):
        return "train"
    return None


def _needs_migration(row: dict) -> bool:
    required = ("schema_version", "id", "source", "text")
    for key in required:
        if key not in row or (key == "text" and not str(row.get("text", "")).strip()):
            return True
    if row.get("schema_version") != SCHEMA_VERSION:
        return True
    return False


def migrate_file(path: Path, *, dry_run: bool = False) -> tuple[int, int]:
    source = _infer_source(path)
    split = _infer_split(path)
    updated = 0
    total = 0
    out_lines: list[str] = []

    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            if not _needs_migration(row) and row.get("source") != "unknown":
                out_lines.append(line)
                continue
            doc = RawDocument.from_row(
                row,
                source=row.get("source") if row.get("source") not in (None, "unknown") else source,
                split=row.get("split") or split,
                row_id=str(row.get("id") or make_id(source, split, i)),
            )
            out_lines.append(doc.to_json())
            updated += 1

    if not dry_run and updated > 0:
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return total, updated


def run_migrate_raw(raw_dir: Path | None = None, *, dry_run: bool = False) -> list[dict]:
    raw_dir = raw_dir or RAW
    results: list[dict] = []
    for path in sorted(raw_dir.rglob("*.jsonl")):
        total, updated = migrate_file(path, dry_run=dry_run)
        rel = str(path.relative_to(ROOT))
        results.append({"path": rel, "lines": total, "migrated": updated})
        if updated:
            print(f"  {rel}: {updated:,}/{total:,} dòng chuẩn hóa")
    migrated_total = sum(r["migrated"] for r in results)
    print(f"\n✓ migrate-raw: {migrated_total:,} dòng cập nhật" + (" (dry-run)" if dry_run else ""))
    return results

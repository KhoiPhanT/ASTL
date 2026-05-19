from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from spike_llm.data.schema import RawDocument


def write_jsonl(path: Path, docs: Iterable[RawDocument]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            if not doc.text:
                continue
            f.write(doc.to_json())
            f.write("\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

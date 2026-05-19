"""Hợp đồng dữ liệu thống nhất giữa các stage pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1"
ENCODED_SCHEMA_VERSION = "1.1"


@dataclass
class RawDocument:
    """Một dòng văn bản thô trong data/raw/*.jsonl."""

    id: str
    source: str
    text: str
    split: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_row(cls, row: dict[str, Any], *, source: str, split: str | None = None, row_id: str) -> RawDocument:
        text = row.get("text") or row.get("TEXT") or row.get("sentence") or row.get("content") or ""
        meta = row.get("meta")
        if meta is None:
            meta = {k: v for k, v in row.items() if k not in ("text", "TEXT", "sentence", "content", "id", "split")}
        return cls(
            id=row_id,
            source=source,
            text=str(text).strip(),
            split=split or row.get("split"),
            meta=meta if isinstance(meta, dict) else {},
        )


def make_id(source: str, split: str | None, index: int) -> str:
    base = f"{source}:{split or 'none'}:{index}"
    return hashlib.sha1(base.encode()).hexdigest()[:16]

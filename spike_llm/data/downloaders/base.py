from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SourceResult:
    source_id: str
    dataset: str
    paths: list[str]
    counts: dict[str, int]

    def to_manifest_entry(self, root: Path) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "dataset": self.dataset,
            "paths": [str(Path(p).relative_to(root)) for p in self.paths],
            "counts": self.counts,
        }

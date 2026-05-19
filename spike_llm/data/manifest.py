from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spike_llm.paths import RAW


def append_run(manifest_path: Path, *, profile: str, config_path: str, entries: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": "1", "runs": []}

    data["runs"].append(
        {
            "profile": profile,
            "config": config_path,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "artifacts": entries,
        }
    )
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def default_manifest_path() -> Path:
    return RAW / "manifest.json"

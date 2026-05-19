from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from spike_llm.data.downloaders.base import SourceResult
from spike_llm.data.downloaders import fineweb, gutenberg, sst2, wikipedia

Handler = Callable[[dict[str, Any], Path], SourceResult]

_REGISTRY: dict[str, Handler] = {
    "huggingface_splits": sst2.fetch,
    "wikipedia_sample": wikipedia.fetch,
    "gutenberg_sample": gutenberg.fetch,
    "fineweb_edu_sample": fineweb.fetch,
}


def run_source(cfg: dict[str, Any], raw_dir: Path) -> SourceResult:
    kind = cfg["kind"]
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown source kind: {kind!r}. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[kind](cfg, raw_dir)

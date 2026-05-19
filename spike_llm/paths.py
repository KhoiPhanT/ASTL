from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"

RAW = DATA / "raw"
PROCESSED = DATA / "processed"
TOKENIZED = DATA / "tokenized"
ENCODED = DATA / "encoded"
ARTIFACTS = ROOT / "artifacts"

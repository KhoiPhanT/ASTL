from __future__ import annotations

import argparse
import sys
from pathlib import Path

from spike_llm.data.migrate_raw import run_migrate_raw
from spike_llm.data.pipeline import run_fetch_config
from spike_llm.data.spike_encode import run_encode
from spike_llm.data.tokenize import run_tokenize
from spike_llm.data.verify import verify_all, verify_encoded_tree, verify_raw_tree, verify_tokenized_tree
from spike_llm.paths import CONFIGS, ROOT


def _resolve_config(path: str) -> Path:
    config = Path(path)
    if not config.is_absolute():
        config = ROOT / config
    if not config.exists():
        print(f"Không tìm thấy config: {config}", file=sys.stderr)
        raise SystemExit(1)
    return config


def _cmd_data_fetch(args: argparse.Namespace) -> int:
    run_fetch_config(_resolve_config(args.config), only=args.only, dry_run=args.dry_run)
    return 0


def _cmd_data_migrate_raw(args: argparse.Namespace) -> int:
    run_migrate_raw(dry_run=args.dry_run)
    return 0


def _cmd_data_tokenize(args: argparse.Namespace) -> int:
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("Cài package: pip install -e .", file=sys.stderr)
        return 1
    run_tokenize(_resolve_config(args.config))
    return 0


def _cmd_data_encode(args: argparse.Namespace) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("Cài package: pip install -e .", file=sys.stderr)
        return 1
    run_encode(_resolve_config(args.config))
    return 0


def _cmd_data_prepare(args: argparse.Namespace) -> int:
    if args.migrate_raw:
        run_migrate_raw()
    tok_cfg = _resolve_config(args.tokenize_config)
    enc_cfg = _resolve_config(args.encode_config)
    run_tokenize(tok_cfg)
    run_encode(enc_cfg)
    return 0


def _cmd_data_verify(args: argparse.Namespace) -> int:
    stage = args.stage
    if stage == "all":
        return verify_all()
    if stage == "raw":
        return verify_raw_tree()
    if stage == "tokenized":
        return verify_tokenized_tree()
    if stage == "encoded":
        return verify_encoded_tree()
    print(f"Stage không hợp lệ: {stage}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="spike-llm", description="Spiking LLM (ASTL) tooling")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="Data pipeline")
    data_sub = data.add_subparsers(dest="data_command", required=True)

    fetch = data_sub.add_parser("fetch", help="Tải corpus → data/raw/")
    fetch.add_argument("--config", default=str(CONFIGS / "data" / "poc.yaml"))
    fetch.add_argument("--only", nargs="+")
    fetch.add_argument("--dry-run", action="store_true")
    fetch.set_defaults(func=_cmd_data_fetch)

    migrate = data_sub.add_parser("migrate-raw", help="Chuẩn hóa data/raw/ → schema v1")
    migrate.add_argument("--dry-run", action="store_true")
    migrate.set_defaults(func=_cmd_data_migrate_raw)

    tokenize = data_sub.add_parser("tokenize", help="Tokenize → data/tokenized/")
    tokenize.add_argument("--config", default=str(CONFIGS / "tokenize" / "poc.yaml"))
    tokenize.set_defaults(func=_cmd_data_tokenize)

    encode = data_sub.add_parser("encode", help="Spike encode (sharded v1.1) → data/encoded/")
    encode.add_argument("--config", default=str(CONFIGS / "encode" / "poc.yaml"))
    encode.set_defaults(func=_cmd_data_encode)

    prepare = data_sub.add_parser("prepare", help="migrate-raw (tuỳ chọn) + tokenize + encode")
    prepare.add_argument("--migrate-raw", action="store_true", help="Chạy migrate-raw trước tokenize")
    prepare.add_argument("--tokenize-config", default=str(CONFIGS / "tokenize" / "poc.yaml"))
    prepare.add_argument("--encode-config", default=str(CONFIGS / "encode" / "poc.yaml"))
    prepare.set_defaults(func=_cmd_data_prepare)

    verify = data_sub.add_parser("verify", help="Kiểm tra data pipeline")
    verify.add_argument(
        "--stage",
        choices=("raw", "tokenized", "encoded", "all"),
        default="all",
        help="Stage cần verify (mặc định: all)",
    )
    verify.set_defaults(func=_cmd_data_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

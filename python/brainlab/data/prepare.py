from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from brainlab.data.corpus import (
    documents_from_text,
    read_text_dir,
    split_files,
    synthetic_docs,
    text_file_paths,
    val_stride,
)
from brainlab.data.pack import PackConfig, pack_stream, split_shards, write_shards
from brainlab.data.shards import discover
from brainlab.spec.config import load_model_spec, load_raw_config
from brainlab.tok.reference import BYTE_TOKENS, Tokenizer
from brainlab.train.objective import tokenizer_provenance


def byte_tokenizer() -> Tokenizer:
    tokens = tuple(bytes([b]) for b in range(BYTE_TOKENS)) + (b"<pad>", b"<eos>")
    return Tokenizer(token_bytes=tokens, merges=(), eos_id=len(tokens) - 1, pad_id=len(tokens) - 2)


def rust_module():
    try:
        import brainlab_rs
    except ImportError:
        return None
    return brainlab_rs


def validate_tokenizer(
    tokenizer: Tokenizer,
    vocab_size: int,
    tokenizer_dir: Path | None = None,
    *,
    allow_smaller_for_smoke: bool = False,
) -> dict[str, object]:
    """Validate the tokenizer/model vocabulary contract, with a narrow smoke-only exception."""
    if tokenizer.vocab_size != vocab_size and not (
        allow_smaller_for_smoke and tokenizer.vocab_size < vocab_size
    ):
        raise SystemExit(
            f"tokenizer vocab {tokenizer.vocab_size} != model vocab_size {vocab_size}; "
            "use the tokenizer trained for this model"
        )
    if tokenizer_dir is not None:
        try:
            on_disk = Tokenizer.load(Path(tokenizer_dir))
        except Exception as exc:
            raise SystemExit(f"cannot verify tokenizer at {tokenizer_dir}: {exc}") from exc
        if tokenizer_provenance(on_disk) != tokenizer_provenance(tokenizer):
            raise SystemExit(
                f"tokenizer object does not match the files in {tokenizer_dir}; "
                "refusing to mix tokenizer versions"
            )
    return tokenizer_provenance(tokenizer)


def _load_rust_vocab(module, tokenizer_dir: Path | None, tokenizer: Tokenizer) -> bool:
    """Load Rust from the same, fingerprint-matched tokenizer used by Python."""
    if tokenizer_dir is None or not Path(tokenizer_dir).is_dir():
        return False
    if not hasattr(module, "load_tokenizer") or not hasattr(module, "encode_docs"):
        return False
    try:
        on_disk = Tokenizer.load(Path(tokenizer_dir))
        if tokenizer_provenance(on_disk) != tokenizer_provenance(tokenizer):
            return False
        rust_size = int(module.load_tokenizer(str(Path(tokenizer_dir))))
    except Exception:
        return False
    return rust_size == tokenizer.vocab_size == on_disk.vocab_size


def encode_docs(
    tokenizer: Tokenizer,
    docs: Sequence[str],
    engine: str = "auto",
    tokenizer_dir: Path | None = None,
) -> tuple[list[list[int]], str]:
    module = rust_module() if engine != "python" else None
    if engine == "rust" and module is None:
        raise SystemExit("--engine rust requires the brainlab_rs extension; use --engine python")
    if module is not None:
        initialized = _load_rust_vocab(module, tokenizer_dir, tokenizer)
        if not initialized and engine == "rust":
            raise SystemExit(
                "--engine rust requires --tokenizer-dir DIR containing the exact tokenizer used "
                "by Python; use --engine python for an in-memory tokenizer"
            )
        if initialized:
            try:
                blob = json.dumps({"docs": list(docs)}).encode("utf-8")
                raw = module.encode_docs(blob)
                parsed = json.loads(bytes(raw).decode("utf-8"))["docs"]
                return [list(map(int, row)) for row in parsed], "rust"
            except Exception as exc:
                if engine == "rust":
                    raise SystemExit(f"Rust tokenizer encoding failed: {exc}") from exc
    return [list(tokenizer.encode(doc)) for doc in docs], "python"


def _validate_split(split_dir: Path, seq_len: int) -> int:
    shards = discover(split_dir)
    if any(shard.seq_len != seq_len for shard in shards):
        bad = next(shard for shard in shards if shard.seq_len != seq_len)
        raise SystemExit(f"{bad.bin_path}: seq_len {bad.seq_len} != {seq_len}")
    return sum(shard.n_sequences for shard in shards)


def _replace_split_directories(staged_root: Path, out_dir: Path) -> None:
    """Replace train and val as one rollback-safe dataset update."""
    out_dir.mkdir(parents=True, exist_ok=True)
    backup_root = staged_root / "previous"
    backup_root.mkdir()
    backed_up: list[str] = []
    installed: list[str] = []
    try:
        for split in ("train", "val"):
            target = out_dir / split
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                raise SystemExit(f"{target} exists and is not a directory; refusing to replace it")
            if target.exists():
                os.replace(target, backup_root / split)
                backed_up.append(split)
        for split in ("train", "val"):
            os.replace(staged_root / split, out_dir / split)
            installed.append(split)
    except BaseException:
        for split in reversed(installed):
            shutil.rmtree(out_dir / split, ignore_errors=True)
        for split in reversed(backed_up):
            backup = backup_root / split
            if backup.exists():
                os.replace(backup, out_dir / split)
        raise


def prepare(
    files: Sequence[tuple[str, str]],
    tokenizer: Tokenizer,
    out_dir: Path,
    cfg: PackConfig,
    val_ratio: float,
    engine: str = "auto",
    doc_sep: str = "blank",
    tokenizer_corpus: Path | None = None,
    tokenizer_dir: Path | None = None,
    smoke_mode: bool = False,
) -> dict[str, object]:
    started = time.time()

    def documents(items: Sequence[tuple[str, str]]) -> list[str]:
        return [doc for _, text in items for doc in documents_from_text(text, doc_sep=doc_sep)]

    train_files, val_files = split_files(files, val_ratio)
    train_names = [name for name, _ in train_files]
    val_names = [name for name, _ in val_files]
    trained_on: set[str] = set()
    if tokenizer_corpus is not None:
        trained_on = {name for name, _ in text_file_paths(tokenizer_corpus)}
        overlap = sorted(set(val_names) & trained_on)
        if overlap:
            raise SystemExit(
                f"the tokenizer was trained on {len(overlap)} of the {len(val_names)} val files "
                f"(for example {overlap[:3]}); train it on the train split only"
            )
    train_docs, used_engine = encode_docs(tokenizer, documents(train_files), engine, tokenizer_dir)
    val_docs, _ = encode_docs(tokenizer, documents(val_files), engine, tokenizer_dir)
    if not train_docs or not val_docs:
        raise SystemExit("every document tokenized to nothing; check the tokenizer and corpus")
    train_stream = pack_stream(train_docs, cfg)
    val_stream = pack_stream(val_docs, cfg)
    if train_stream.size == 0 or val_stream.size == 0:
        raise SystemExit(f"packing produced train={train_stream.size} val={val_stream.size} tokens")
    train_shards = split_shards(train_stream, cfg)
    val_shards = split_shards(val_stream, cfg)
    tokenizer_meta = tokenizer_provenance(tokenizer)
    manifest_metadata = {
        "data_format": "pretraining",
        "format_version": 1,
        "training_mode": "synthetic_smoke" if smoke_mode else "standard",
        "tokenizer": tokenizer_meta,
    }
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_root = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.prepare.", dir=out_dir.parent))
    try:
        write_shards(train_shards, staged_root / "train", "train", cfg, train_names, metadata=manifest_metadata)
        write_shards(val_shards, staged_root / "val", "val", cfg, val_names, metadata=manifest_metadata)
        staged_train_sequences = _validate_split(staged_root / "train", cfg.seq_len)
        staged_val_sequences = _validate_split(staged_root / "val", cfg.seq_len)
        if staged_train_sequences != int(train_stream.size) // cfg.seq_len:
            raise SystemExit("staged train shard count does not match the packed token stream")
        if staged_val_sequences != int(val_stream.size) // cfg.seq_len:
            raise SystemExit("staged val shard count does not match the packed token stream")
        _replace_split_directories(staged_root, out_dir)
    finally:
        shutil.rmtree(staged_root, ignore_errors=True)
    return {
        "files": len(files),
        "train_files": len(train_names),
        "val_files": len(val_names),
        "val_stride": val_stride(val_ratio) if val_ratio > 0 else None,
        "val_fraction": round(len(val_names) / len(files), 4) if files else 0.0,
        "doc_sep": doc_sep,
        "tokenizer_corpus": str(tokenizer_corpus) if tokenizer_corpus else None,
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "tokens_train": int(train_stream.size),
        "tokens_val": int(val_stream.size),
        "train_sequences": int(train_stream.size) // cfg.seq_len,
        "val_sequences": int(val_stream.size) // cfg.seq_len,
        "shards_train": len(train_shards),
        "shards_val": len(val_shards),
        "seq_len": cfg.seq_len,
        "shard_tokens": cfg.shard_tokens,
        "engine": used_engine,
        "training_mode": "synthetic_smoke" if smoke_mode else "standard",
        "tokenizer": tokenizer_meta,
        "seconds": round(time.time() - started, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brainlab-prepare", description="Tokenize and pack a corpus into train and val shards.")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="directory with tokenizer.bin or vocab.json plus merges.txt")
    parser.add_argument("--charlevel", action="store_true", help="use the 258-token byte vocab, no trained merges")
    parser.add_argument("--out", type=Path, default=Path("data/packed"))
    parser.add_argument("--synthetic", type=int, default=0, help="generate N words of deterministic text instead of reading --corpus")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--shard-tokens", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--engine", choices=("auto", "rust", "python"), default="auto")
    parser.add_argument("--doc-sep", default="blank", help="blank | line | file, or a literal document separator string")
    parser.add_argument("--tokenizer-corpus", type=Path, default=None,
                        help="corpus the BPE merges were trained on; errors out if it contains val files")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    raw = load_raw_config()
    spec = load_model_spec()
    data_cfg = raw["data"]
    tok_cfg = raw["tokenizer"]
    seq_len = args.seq_len or int(raw["batch"]["seq_len"])
    shard_tokens = args.shard_tokens or int(data_cfg["shard_tokens"])
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_cfg["val_ratio"])
    seed = args.seed if args.seed is not None else int(raw["schedule"]["seed"])
    vocab_size = int(tok_cfg["vocab_size"])
    if vocab_size != spec.vocab_size:
        raise SystemExit(
            f"spec/model_config.toml vocab_size {spec.vocab_size} != tokenizer config vocab_size {vocab_size}"
        )

    if args.charlevel:
        tokenizer = byte_tokenizer()
    elif args.tokenizer_dir:
        tokenizer = Tokenizer.load(args.tokenizer_dir)
    else:
        raise SystemExit("pass --tokenizer-dir DIR or --charlevel")
    smoke_mode = args.synthetic > 0 and tokenizer.vocab_size < spec.vocab_size
    tokenizer_meta = validate_tokenizer(
        tokenizer, spec.vocab_size, args.tokenizer_dir,
        allow_smaller_for_smoke=smoke_mode,
    )

    if args.synthetic:
        files = [(f"{index:06d}.txt", text) for index, text in enumerate(synthetic_docs(args.synthetic, seed=seed))]
    else:
        files = read_text_dir(args.corpus)
        if not files:
            raise SystemExit(f"no .txt files under {args.corpus}")
    cfg = PackConfig(
        seq_len=seq_len,
        shard_tokens=shard_tokens if shard_tokens % seq_len == 0 else (shard_tokens // seq_len) * seq_len,
        eos_id=tokenizer.eos_id,
    )
    report = prepare(
        files, tokenizer, args.out, cfg, val_ratio, args.engine, args.doc_sep,
        args.tokenizer_corpus, args.tokenizer_dir, smoke_mode,
    )
    report["tokenizer"] = tokenizer_meta
    report["tokenizer_vocab"] = tokenizer.vocab_size
    report["training_mode"] = "synthetic_smoke" if smoke_mode else "standard"
    report["corpus_words"] = sum(len(text.split()) for _, text in files)
    (args.out / "prepare_report.json").parent.mkdir(parents=True, exist_ok=True)
    (args.out / "prepare_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


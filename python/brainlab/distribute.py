from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from brainlab.export.to_safetensors import load_metadata, spec_from_checkpoint
from brainlab.spec.config import load_model_spec, repo_root
from brainlab.tok.reference import Tokenizer

MANIFEST_NAME = "manifest.json"
BUNDLE_SCHEMA_VERSION = 1
TOKENIZER_FILES = ("tokenizer.bin", "vocab.json", "merges.txt")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_table(root: Path) -> dict[str, dict[str, Any]]:
    artifacts: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"bundle must not contain symlinks: {path}")
        if not path.is_file() or path.name == MANIFEST_NAME:
            continue
        relative = path.relative_to(root).as_posix()
        artifacts[relative] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    if not artifacts:
        raise ValueError("cannot write an empty model bundle")
    return artifacts


def _write_manifest(root: Path, model: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "model": model,
        "artifacts": _artifact_table(root),
    }
    destination = root / MANIFEST_NAME
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    root = bundle_dir.resolve()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path} is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported bundle schema {manifest.get('schema_version')!r}; "
            f"expected {BUNDLE_SCHEMA_VERSION}"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("manifest.artifacts must be a non-empty object")
    for relative in artifacts:
        candidate = PurePosixPath(relative)
        if candidate.is_absolute() or ".." in candidate.parts or not candidate.parts:
            raise ValueError(f"unsafe artifact path in manifest: {relative!r}")

    # Hugging Face snapshot_download stores local bookkeeping under this path.
    # It is not part of the published model payload and is deliberately excluded.
    actual_files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"bundle must not contain symlinks: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative == MANIFEST_NAME:
            continue
        parts = PurePosixPath(relative).parts
        if len(parts) >= 2 and parts[:2] == (".cache", "huggingface"):
            continue
        actual_files.add(relative)
    expected_files = set(artifacts)
    unlisted = sorted(actual_files - expected_files)
    missing = sorted(expected_files - actual_files)
    if unlisted:
        raise ValueError(f"bundle contains files not covered by manifest: {unlisted[:8]}")
    if missing:
        raise ValueError(f"manifest lists missing files: {missing[:8]}")

    for relative, record in artifacts.items():
        candidate = PurePosixPath(relative)
        if candidate.is_absolute() or ".." in candidate.parts or not candidate.parts:
            raise ValueError(f"unsafe artifact path in manifest: {relative!r}")
        if not isinstance(record, dict):
            raise ValueError(f"invalid artifact record for {relative!r}")
        expected_hash = record.get("sha256")
        expected_size = record.get("size_bytes")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError(f"invalid SHA-256 value for {relative!r}")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"invalid size_bytes value for {relative!r}")
        path = root.joinpath(*candidate.parts)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"bundle artifact is missing or not a regular file: {relative}")
        resolved = path.resolve()
        if root not in resolved.parents:
            raise ValueError(f"artifact resolves outside the bundle: {relative}")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"{relative}: size {actual_size} != manifest {expected_size}")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"{relative}: SHA-256 does not match manifest")
    return manifest


def create_bundle(
    checkpoint: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    *,
    force: bool = False,
    license_id: str | None = None,
) -> Path:
    checkpoint = checkpoint.resolve()
    tokenizer_dir = tokenizer_dir.resolve()
    target = out_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"tokenizer directory not found: {tokenizer_dir}")
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists; pass --force to replace it")
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(f"bundle destination is not a directory: {target}")
    if license_id is not None and not re.fullmatch(r"[A-Za-z0-9.+-]+", license_id):
        raise ValueError("license must be a simple SPDX-like identifier, for example apache-2.0")

    checkpoint_spec = spec_from_checkpoint(checkpoint)
    canonical_spec = load_model_spec()
    if checkpoint_spec != canonical_spec:
        raise ValueError(
            "checkpoint model spec does not match spec/model_config.toml; "
            "do not distribute a checkpoint from a different architecture revision"
        )
    tokenizer = Tokenizer.load(tokenizer_dir)
    if tokenizer.vocab_size != checkpoint_spec.vocab_size:
        raise ValueError(
            f"tokenizer vocab {tokenizer.vocab_size} != model vocab {checkpoint_spec.vocab_size}"
        )
    missing = [name for name in TOKENIZER_FILES if not (tokenizer_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("tokenizer bundle is incomplete; missing " + ", ".join(missing))

    text_tokenizer = Tokenizer.from_vocab_files(
        tokenizer_dir / "vocab.json",
        tokenizer_dir / "merges.txt",
    )
    if (
        text_tokenizer.token_bytes != tokenizer.token_bytes
        or text_tokenizer.merges != tokenizer.merges
        or text_tokenizer.eos_id != tokenizer.eos_id
        or text_tokenizer.pad_id != tokenizer.pad_id
    ):
        raise ValueError(
            "tokenizer.bin does not match vocab.json and merges.txt; "
            "rebuild the tokenizer artifacts before packaging"
        )

    metadata = load_metadata(checkpoint)
    root = repo_root()
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
    backup: Path | None = None
    try:
        shutil.copy2(checkpoint, stage / "model.safetensors")
        shutil.copy2(root / "spec" / "model_config.toml", stage / "model_config.toml")
        token_out = stage / "tokenizer"
        token_out.mkdir()
        for name in TOKENIZER_FILES:
            shutil.copy2(tokenizer_dir / name, token_out / name)

        config = {
            "format": "brainlab-safetensors",
            "model_name": checkpoint_spec.name,
            "spec_version": metadata.get("brainlab.spec_version"),
            "parameter_count": checkpoint_spec.param_count,
            "model": checkpoint_spec.to_dict(),
            "license": license_id,
            "tokenizer": {
                "format": "brainlab-byte-level-bpe",
                "format_version": tokenizer.format_version,
                "vocab_size": tokenizer.vocab_size,
                "tokenizer_path": "tokenizer/tokenizer.bin",
                "vocab_path": "tokenizer/vocab.json",
                "merges_path": "tokenizer/merges.txt",
                "special_tokens": dict(tokenizer.special_tokens),
            },
            "checkpoint": {
                "training_step": metadata.get("brainlab.checkpoint_step"),
                "training_status": metadata.get("brainlab.training_status", "not_recorded"),
            },
        }
        (stage / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (stage / ".gitattributes").write_text(
            "*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
            encoding="utf-8",
        )
        license_text = (
            f"Declared model license identifier: {license_id}. Review the corresponding terms."
            if license_id
            else "No model-specific license is declared. Public upload is blocked until the publisher chooses one."
        )
        card = f"""# {checkpoint_spec.name}

This is a BrainLab model release using the repository's versioned Safetensors
weight contract (spec version {metadata.get("brainlab.spec_version")}).

## Architecture

- Parameters: {checkpoint_spec.param_count:,}
- Hidden width: {checkpoint_spec.d_model}
- Transformer layers: {checkpoint_spec.n_layers}
- Attention: {checkpoint_spec.n_heads} query heads and {checkpoint_spec.n_kv_heads} KV heads (GQA)
- Experts: {checkpoint_spec.n_experts}, top-{checkpoint_spec.experts_per_token}
- Vocabulary: {checkpoint_spec.vocab_size}
- Context window: {checkpoint_spec.context_len}
- Weight file: model.safetensors
- Tokenizer: custom BrainLab byte-level BPE under tokenizer/

## Loading

Use the tokenizer included in this release. It is not interchangeable with
GPT-2, BERT, or a generic Hugging Face tokenizer. The repository's Rust runtime
and Python reference loader implement the exact format contract.

The Rust CUDA runtime is built with the optional cuda Cargo feature. This
release contains weights and tokenizer artifacts; it does not bundle CUDA
drivers, the CUDA toolkit, or compiled runtime binaries.

## Training and evaluation status

Training step metadata: {metadata.get("brainlab.checkpoint_step", "not recorded")}

Training status metadata: {metadata.get("brainlab.training_status", "not recorded")}

A checkpoint's existence is not a quality claim. Consult accompanying
evaluation reports and the exact source revision before using this model.

## Integrity

manifest.json contains the byte size and SHA-256 digest for every artifact
except the manifest itself. Run python -m brainlab distribute verify --bundle
PATH after downloading the files.

## License

{license_text}
"""
        (stage / "README.md").write_text(card, encoding="utf-8")
        model_record = {
            "name": checkpoint_spec.name,
            "spec_version": metadata.get("brainlab.spec_version"),
            "parameter_count": checkpoint_spec.param_count,
            "training_step": metadata.get("brainlab.checkpoint_step"),
            "training_status": metadata.get("brainlab.training_status", "not_recorded"),
            "license_status": license_id or "not_declared",
        }
        _write_manifest(stage, model_record)
        verify_bundle(stage)

        if target.exists():
            backup = target.with_name(f".{target.name}.backup")
            if backup.exists():
                shutil.rmtree(backup)
            target.replace(backup)
        stage.replace(target)
        if backup is not None:
            shutil.rmtree(backup)
        return target
    except Exception:
        if backup is not None and backup.exists():
            if target.exists():
                shutil.rmtree(target)
            backup.replace(target)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def upload_bundle(
    bundle_dir: Path,
    repo_id: str,
    *,
    private: bool,
    revision: str | None = None,
) -> str:
    manifest = verify_bundle(bundle_dir)
    if not private and manifest["model"].get("license_status") in (None, "not_declared"):
        raise ValueError("public model upload requires a declared model license; repackage with --license")
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError(
            'Hugging Face upload requires the optional dependency: pip install -e ".[data]"'
        ) from error

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    kwargs: dict[str, Any] = {
        "folder_path": str(bundle_dir),
        "repo_id": repo_id,
        "repo_type": "model",
        "commit_message": "Publish verified BrainLab model bundle",
    }
    if revision:
        kwargs["revision"] = revision
    commit = api.upload_folder(**kwargs)
    return str(getattr(commit, "oid", getattr(commit, "commit_url", commit)))


def download_bundle(repo_id: str, revision: str, out_dir: Path) -> Path:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be a full 40-character Hub commit SHA for reproducible downloads")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            'Hugging Face download requires the optional dependency: pip install -e ".[data]"'
        ) from error

    location = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            local_dir=str(out_dir),
        )
    )
    verify_bundle(location)
    return location


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="brainlab distribute",
        description="Package, verify, upload, and pin BrainLab model releases.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    package = commands.add_parser("package", help="build a validated model bundle")
    package.add_argument("--checkpoint", type=Path, required=True)
    package.add_argument("--tokenizer-dir", type=Path, required=True)
    package.add_argument("--out", type=Path, required=True)
    package.add_argument("--force", action="store_true")
    package.add_argument("--license", dest="license_id", default=None, help="model license identifier")

    verify = commands.add_parser("verify", help="verify every packaged artifact hash")
    verify.add_argument("--bundle", type=Path, required=True)

    upload = commands.add_parser("upload", help="upload a verified bundle to the Hugging Face Hub")
    upload.add_argument("--bundle", type=Path, required=True)
    upload.add_argument("--repo-id", required=True)
    upload.add_argument("--private", action="store_true")
    upload.add_argument("--revision", default=None, help="existing Hub branch to update")

    download = commands.add_parser("download", help="download one immutable Hub model revision")
    download.add_argument("--repo-id", required=True)
    download.add_argument("--revision", required=True, help="full 40-character Hub commit SHA")
    download.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "package":
        result = create_bundle(
            args.checkpoint,
            args.tokenizer_dir,
            args.out,
            force=args.force,
            license_id=args.license_id,
        )
        print(f"verified model bundle: {result}")
    elif args.command == "verify":
        manifest = verify_bundle(args.bundle)
        print(
            f"verified {len(manifest['artifacts'])} artifacts for "
            f"{manifest['model'].get('name', 'unknown model')}"
        )
    elif args.command == "upload":
        commit = upload_bundle(
            args.bundle,
            args.repo_id,
            private=args.private,
            revision=args.revision,
        )
        print(f"published {args.repo_id} at commit {commit}")
    elif args.command == "download":
        result = download_bundle(args.repo_id, args.revision, args.out)
        print(f"downloaded and verified {args.repo_id}@{args.revision}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


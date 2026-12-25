from __future__ import annotations

import json

import pytest

from brainlab.distribute import _write_manifest, verify_bundle



def test_bundle_manifest_verifies_all_artifacts(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"test-weights")
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer.bin").write_bytes(b"tokenizer-fixture")
    _write_manifest(tmp_path, {"name": "test-model", "parameter_count": 12})

    manifest = verify_bundle(tmp_path)
    assert manifest["model"]["name"] == "test-model"
    assert set(manifest["artifacts"]) == {
        "model.safetensors",
        "tokenizer/tokenizer.bin",
    }


def test_bundle_verification_detects_corruption(tmp_path):
    payload = tmp_path / "model.safetensors"
    payload.write_bytes(b"original")
    _write_manifest(tmp_path, {"name": "test-model"})
    payload.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="size|SHA-256"):
        verify_bundle(tmp_path)


def test_bundle_verification_rejects_path_traversal(tmp_path):
    manifest = {
        "schema_version": 1,
        "model": {"name": "test-model"},
        "artifacts": {
            "../outside.bin": {
                "size_bytes": 1,
                "sha256": "0" * 64,
            }
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="unsafe artifact path"):
        verify_bundle(tmp_path)


def test_bundle_verification_rejects_unknown_schema(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"schema_version": 99, "artifacts": {}, "model": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported bundle schema"):
        verify_bundle(tmp_path)



def test_bundle_verification_rejects_unmanifested_files(tmp_path):
    payload = tmp_path / "model.safetensors"
    payload.write_bytes(b"weights")
    _write_manifest(tmp_path, {"name": "test-model"})
    (tmp_path / "unexpected.bin").write_bytes(b"unverified")

    with pytest.raises(ValueError, match="not covered by manifest"):
        verify_bundle(tmp_path)

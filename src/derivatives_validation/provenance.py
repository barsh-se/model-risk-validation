from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_stage_manifest(
    output: Path, data: Path, models: Path, config: Path, tables: list[str],
    *, remediated: Path | None = None,
) -> None:
    """Record the exact inputs and generated tables for a research stage."""
    manifest = {
        "data_manifest_sha256": file_hash(data / "manifest.json"),
        "model_manifest_sha256": file_hash(models / "manifest.json"),
        "config_sha256": {
            path.name: file_hash(path) for path in sorted(config.glob("*.yaml"))
        },
        "table_sha256": {
            f"{name}.csv": file_hash(output / f"{name}.csv") for name in sorted(tables)
        },
    }
    if remediated is not None:
        manifest["remediated_manifest_sha256"] = file_hash(remediated / "manifest.json")
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def verify_stage_manifest(
    output: Path, data: Path, models: Path, config: Path, *, remediated: Path | None = None
) -> dict:
    """Reject mixed research stages or altered result tables."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "data_manifest_sha256": file_hash(data / "manifest.json"),
        "model_manifest_sha256": file_hash(models / "manifest.json"),
        "config_sha256": {
            path.name: file_hash(path) for path in sorted(config.glob("*.yaml"))
        },
    }
    if remediated is not None:
        expected["remediated_manifest_sha256"] = file_hash(remediated / "manifest.json")
    for field, value in expected.items():
        if manifest[field] != value:
            raise ValueError(f"Provenance mismatch in {output}: {field}.")
    for name, digest in manifest["table_sha256"].items():
        if file_hash(output / name) != digest:
            raise ValueError(f"Result checksum mismatch in {output}: {name}.")
    return manifest

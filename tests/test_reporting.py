import json
import shutil
from pathlib import Path

import pytest

from derivatives_validation.provenance import (
    file_hash,
    verify_stage_manifest,
    write_stage_manifest,
)
from derivatives_validation.reporting import SUMMARY_FILES, save_research_report

ROOT = Path(__file__).resolve().parents[1]


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_stage_manifest_rejects_modified_evidence(tmp_path):
    data = tmp_path / "data"
    models = tmp_path / "models"
    config = tmp_path / "config"
    output = tmp_path / "output"
    for directory in (data, models, config, output):
        directory.mkdir()
    _json(data / "manifest.json", {"fixture": "data"})
    _json(models / "manifest.json", {"fixture": "models"})
    (config / "config.yaml").write_text("seed: 7\n", encoding="utf-8")
    table = output / "summary.csv"
    table.write_text("error\n0.1\n", encoding="utf-8")
    write_stage_manifest(output, data, models, config, ["summary"])
    verify_stage_manifest(output, data, models, config)
    table.write_text("error\n0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Result checksum mismatch"):
        verify_stage_manifest(output, data, models, config)


def test_publish_report_from_committed_evidence(tmp_path):
    """Exercise report generation using measured tables and temporary fixture manifests."""
    evidence = ROOT / "results"
    config = ROOT / "configs"
    data = tmp_path / "data"
    models = tmp_path / "models"
    remediated = tmp_path / "remediated"
    prior = tmp_path / "prior"
    results = tmp_path / "results"
    reports = tmp_path / "reports"
    for directory in (data, models, remediated, prior):
        directory.mkdir()
    for source in (evidence / "data").glob("*.csv"):
        shutil.copyfile(source, data / source.name)
    _json(data / "manifest.json", {
        "profile": "demo", "seeds": {"fixture": 7},
        "config_sha256": {path.name: file_hash(path) for path in config.glob("*.yaml")},
        "data_sha256": {path.name: file_hash(path) for path in data.glob("*.csv")},
    })
    for name in ("development_metrics", "training_history"):
        shutil.copyfile(evidence / "estimation" / f"{name}.csv", models / f"{name}.csv")
    _json(models / "manifest.json", {"data_hashes": {}, "artifact_sha256": {}})
    _json(remediated / "manifest.json", {
        "baseline_manifest_sha256": file_hash(models / "manifest.json"),
        "artifact_sha256": {},
    })
    for stage, names in SUMMARY_FILES.items():
        directory = prior / stage
        directory.mkdir()
        for name in names:
            shutil.copyfile(evidence / stage / f"{name}.csv", directory / f"{name}.csv")
        write_stage_manifest(
            directory, data, models, config, list(names),
            remediated=remediated if stage == "remediation" else None,
        )
    report = save_research_report(data, models, remediated, config, prior, results, reports)
    assert report.read_text(encoding="utf-8").count("\n## ") == 16
    assert len(list((results / "figures").glob("*.png"))) == 9
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["report_sha256"] == file_hash(report)
    assert all(file_hash(results / name) == digest
               for name, digest in manifest["results_sha256"].items())

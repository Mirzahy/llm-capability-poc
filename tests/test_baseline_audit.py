"""Checks for the preservation/audit tooling, independent of experiment training."""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def audit():
    script = Path(__file__).resolve().parents[1] / "scripts/audit_baseline.py"
    spec = importlib.util.spec_from_file_location("baseline_audit_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_classification_metrics(audit):
    result, perclass, matrix = audit.metrics([0, 1, 2, 2], [0, 0, 0, 2])
    assert matrix == [[1, 0, 0], [1, 0, 0], [1, 0, 1]]
    assert result["accuracy"] == .5
    assert perclass[0]["precision"] == pytest.approx(1/3)
    assert perclass[1]["recall"] == 0
    assert perclass[2]["f1"] == pytest.approx(2/3)
    assert result["macro_f1"] == pytest.approx((.5+0+2/3)/3)


def test_metrics_reject_invalid_or_missing_predictions(audit):
    with pytest.raises(ValueError):
        audit.metrics([0], [])
    with pytest.raises(ValueError):
        audit.metrics([-1], [0])
    with pytest.raises(ValueError):
        audit.metrics([0], [3])


def test_snapshot_verification_detects_tampering_without_rewriting(audit, tmp_path):
    audit.BASE = tmp_path / "baseline"
    audit.ROOT = tmp_path / "original"
    audit.BASE.mkdir()
    audit.ROOT.mkdir()
    source = audit.ROOT / "evidence.txt"
    source.write_bytes(b"original measurement")
    target = audit.BASE / "copy.txt"
    target.write_bytes(source.read_bytes())
    (audit.BASE / "manifest.json").write_text(json.dumps({"files": [
        {"snapshot_path": "copy.txt", "source_path": "evidence.txt", "sha256": audit.digest(source)}]}))
    (audit.BASE / "audit_checksums.json").write_text("{}")
    audit.verify_snapshot(check_sources=True)
    target.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="Integrity verification failed"):
        audit.verify_snapshot()
    assert target.read_bytes() == b"tampered"  # verification never repairs evidence
    assert source.read_bytes() == b"original measurement"


def test_preservation_and_output_helpers_refuse_overwrite(audit, tmp_path):
    audit.BASE = tmp_path
    with pytest.raises(FileExistsError):
        audit.preserve()
    path = tmp_path / "result.json"
    audit.write_json(path, {"value": 1})
    with pytest.raises(FileExistsError):
        audit.write_json(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import b1_run_support as support


@pytest.fixture
def harness_contract(monkeypatch):
    # Exercise the producer independently of the unmerged harness. The handoff
    # also runs against the pinned real harness in an integrated checkout.
    def load(path):
        data = Path(path).read_bytes()
        return {"file": str(path), "sha256": hashlib.sha256(data).hexdigest(), "record": json.loads(data)}

    contract = SimpleNamespace(
        CALIBRATION_N=6,
        epsilon_from_max=lambda maximum: 0.26 if maximum == 0.25 else maximum,
        policy_problems=lambda readback, fp32: [],
        policy_key=lambda readback: readback,
        load_calibration=load,
        calibration_problems=lambda loaded, epsilon: (
            [] if loaded["record"]["epsilon"] == epsilon else ["epsilon mismatch"]
        ),
    )
    monkeypatch.setitem(sys.modules, "harness", contract)


def test_party_environment_uses_explicit_devices_and_import_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    monkeypatch.setenv("LD_PRELOAD", "/unexpected/library.so")
    monkeypatch.setenv("PYTHONPATH", "/unexpected/modules")
    env = support.party_environment(tmp_path, "")
    assert set(env) == {"PATH", "LC_ALL", "PYTHONNOUSERSITE", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"}
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PYTHONPATH"].split(":") == [
        str(tmp_path), str(tmp_path / "src"), str(tmp_path / "tests/b1"),
    ]


@pytest.mark.parametrize("runner_valid,strict_divergences,maximum,evidence_valid", [
    (True, 0, 0.25, True),
    (False, 0, 0.25, False),
    (True, 1, 0.25, False),
    (True, 0, 0.24, False),  # a rounded epsilon equal to the positive maximum is invalid
    (True, 0, float("nan"), False),
])
def test_calibration_result_preserves_invalid_attempts(
    tmp_path, harness_contract, runner_valid, strict_divergences, maximum, evidence_valid,
):
    path = tmp_path / "calibration.json"
    state = {"bf16": {"environment": {}}, "fp32": {"environment": {}}}
    result = support.write_calibration_result(
        path,
        runner_summary={"valid": runner_valid, "invalid_reasons": [] if runner_valid else ["runner error"]},
        delta_by_batch={1: [0, 0.02], 4: [0.03, 0.04], 16: [0.05, maximum]},
        settings=state,
        start_settings=state,
        strict_divergences=strict_divergences,
    )
    assert json.loads(path.read_text()) == result
    assert result["valid"] is evidence_valid
    assert result["invalid"] == result["invalid_reasons"]
    assert bool(result["invalid"]) is not evidence_valid
    assert result["epsilon"] == (0.26 if evidence_valid else None)
    if not runner_valid:
        assert "measurement runner: runner error" in result["invalid"]
    if evidence_valid:
        assert result["delta"] == {
            "n": 6, "p50": 0.03, "p95": 0.25, "p99": 0.25, "max": 0.25,
            "max_by_batch": {"1": 0.02, "4": 0.04, "16": 0.25},
        }


def test_calibration_loader_rejects_any_other_worktree_bytes(tmp_path, harness_contract, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True)

    git("init", "-q")
    path = tmp_path / "calibration.json"
    path.write_text('{"epsilon": 0.26, "delta": {"max": 0.25}}\n')
    git("add", path.name)
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Fixture")
    sha = git("rev-parse", "HEAD").strip()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-the-result-repository"))
    loaded = support.load_registered_calibration(tmp_path, path, sha, 0.26)
    assert loaded["record"]["epsilon"] == 0.26
    with pytest.raises(ValueError, match="epsilon mismatch"):
        support.load_registered_calibration(tmp_path, path, sha, 0.25)
    path.write_text('{"epsilon": 0.26, "changed": true}\n')
    with pytest.raises(ValueError, match="registered Git blob"):
        support.load_registered_calibration(tmp_path, path, sha, 0.26)

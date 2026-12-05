"""Tests of the B1 launcher and calibration handoff (scripts/b1_run_support.py) against the real
harness (tests/b1/harness.py). Party launches run on CPU with CUDA_VISIBLE_DEVICES="": the D7
setters and read-backs are the same calls there, and no model is loaded."""

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import b1_run_support as support

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests/b1"))
harness = pytest.importorskip("harness")


def launch(tmp_path, entry, *, backend="math", dtype="fp32", name="party"):
    evidence = tmp_path / name
    process = support.launch_party(
        REPO, f"scripts.b1_party_fixtures:{entry}", [], evidence=evidence, backend=backend,
        dtype=dtype, cuda_visible_devices="",
    )
    return process, evidence


def finish(process, evidence, backend="math", dtype="fp32"):
    return support.finish_party(process, evidence, backend=backend, dtype=dtype, timeout=120)


def exit_record(evidence):
    return json.loads((evidence / "exit.json").read_text())


# --- launch ---------------------------------------------------------------------------------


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


@pytest.mark.parametrize("backend,dtype", [("math", "fp32"), ("mem_efficient", "bf16")])
def test_a_clean_party_is_accepted_with_its_backend(tmp_path, backend, dtype):
    process, evidence = launch(tmp_path, "forward", backend=backend, dtype=dtype)
    readbacks = finish(process, evidence, backend, dtype)
    for label in ("start", "end"):
        readback = readbacks[label]
        assert readback == json.loads((evidence / f"{label}.json").read_text())
        assert harness.policy_problems(readback, dtype == "fp32") == []
        assert [n for n, on in readback["sdp_enabled"].items() if on] == [backend]
        assert readback["environment"] == {"CUDA_VISIBLE_DEVICES": ""}
    assert exit_record(evidence) == {
        "returncode": 0, "backend": backend, "dtype": dtype, "problems": [],
    }
    assert support.accepted_readbacks(evidence)[1] == []


def test_a_forbidden_variable_stops_a_direct_launch_before_torch(tmp_path):
    env = support.party_environment(REPO, "") | {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}
    evidence = tmp_path / "party"
    run = subprocess.run(
        [sys.executable, "-m", "scripts.b1_run_support", str(evidence), "math", "fp32",
         "scripts.b1_party_fixtures:forward"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode != 0
    assert "D7 forbids launch variables: ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']" in run.stderr
    assert not evidence.exists()


def test_an_fp32_party_must_use_math(tmp_path):
    process, evidence = launch(tmp_path, "forward", backend="mem_efficient", dtype="fp32")
    with pytest.raises(ValueError, match="party exited"):
        finish(process, evidence, "mem_efficient", "fp32")
    record = exit_record(evidence)
    assert record["returncode"] != 0
    assert any("start.json unreadable" in p for p in record["problems"])


def test_a_policy_change_in_the_entry_point_is_caught_in_both_processes(tmp_path):
    process, evidence = launch(tmp_path, "enable_tf32")
    with pytest.raises(ValueError, match="allow_tf32"):
        finish(process, evidence)
    assert json.loads((evidence / "end.json").read_text())["allow_tf32"] is True
    record = exit_record(evidence)
    assert record["returncode"] != 0
    assert "arithmetic policy changed between the start and end read-backs" in record["problems"]
    assert support.accepted_readbacks(evidence)[0] is None


def test_an_entry_point_that_exits_is_not_a_finished_party(tmp_path):
    process, evidence = launch(tmp_path, "exit_early")
    with pytest.raises(ValueError, match="end.json unreadable"):
        finish(process, evidence)
    assert exit_record(evidence)["returncode"] != 0


def test_an_entry_point_that_leaves_a_thread_running_is_refused(tmp_path):
    process, evidence = launch(tmp_path, "linger")
    with pytest.raises(ValueError, match="end.json unreadable"):
        finish(process, evidence)
    assert not (evidence / "end.json").exists()


def test_run_party_refuses_a_process_that_already_imported_torch(tmp_path):
    import torch  # noqa: F401

    with pytest.raises(RuntimeError, match="before importing Torch"):
        support.run_party(tmp_path / "party", "math", "fp32", "scripts.b1_party_fixtures:forward", [])
    assert not (tmp_path / "party").exists()


# --- files ----------------------------------------------------------------------------------


def test_write_json_never_overwrites_and_never_truncates(tmp_path):
    path = tmp_path / "record.json"
    support.write_json(path, {"a": 1})
    with pytest.raises(FileExistsError):
        support.write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}
    nan_path = tmp_path / "nan.json"
    with pytest.raises(ValueError):
        support.write_json(nan_path, {"power_w": math.nan})
    assert not nan_path.exists()


# --- calibration result ---------------------------------------------------------------------


def readback(backend):
    return {
        **harness.PINNED,
        "environment": {"CUDA_VISIBLE_DEVICES": ""},
        "sdp_enabled": {n: n == backend for n in harness.SDP_BACKENDS},
        "cudnn_allow_tf32": True,
        "deterministic_algorithms": False,
    }


def party_dir(root, name, *, backend, dtype, end=None, exit_problems=(), returncode=0):
    directory = root / name
    directory.mkdir()
    support.write_json(directory / "start.json", readback(backend))
    support.write_json(directory / "end.json", end or readback(backend))
    support.write_json(directory / "exit.json", {
        "returncode": returncode, "backend": backend, "dtype": dtype,
        "problems": list(exit_problems),
    })
    return directory


@pytest.fixture
def parties(tmp_path):
    root = tmp_path / "parties"
    root.mkdir()
    return {
        "bf16": party_dir(root, "bf16", backend="mem_efficient", dtype="bf16"),
        "fp32": party_dir(root, "fp32", backend="math", dtype="fp32"),
    }


PER_BATCH = harness.CALIBRATION_N // len(support.BATCH_SIZES)


def deltas(maximum=0.25):
    return {1: [0.0] * PER_BATCH, 4: [0.03] * PER_BATCH, 16: [0.05] * (PER_BATCH - 1) + [maximum]}


def calibrate(tmp_path, evidence, **changes):
    arguments = {
        "runner_summary": {"valid": True, "invalid_reasons": []},
        "delta_by_batch": deltas(),
        "evidence": evidence,
        "strict_divergences": 0,
    } | changes
    path = tmp_path / "calibration.json"
    record = support.write_calibration_result(path, **arguments)
    assert harness.loads_strict(path.read_text()) == record
    assert record["invalid"] == record["invalid_reasons"]
    assert record["valid"] is (record["invalid"] == [])
    return record


def test_a_valid_calibration_gets_the_harness_epsilon(tmp_path, parties):
    record = calibrate(tmp_path, parties)
    assert record["valid"] is True, record["invalid"]
    assert record["epsilon"] == harness.epsilon_from_max(0.25) == 0.26
    assert record["delta"] == {
        "n": harness.CALIBRATION_N, "p50": 0.03, "p95": 0.05, "p99": 0.05, "max": 0.25,
        "max_by_batch": {"1": 0.0, "4": 0.03, "16": 0.25},
    }
    assert record["settings"] == {"bf16": readback("mem_efficient"), "fp32": readback("math")}
    assert record["start_settings"] == record["settings"]


@pytest.mark.parametrize("case", [
    "runner invalid", "runner nan", "strict divergence", "delta nan", "delta short",
    "party rejected", "party exit nonzero", "party drift", "party missing", "bf16 ran as fp32",
    "fp32 party not math", "no exit record", "bf16 backend not the recorded one",
])
def test_an_invalid_calibration_is_kept_without_an_epsilon(tmp_path, parties, case):
    changes = {}
    root = tmp_path / "parties"
    if case == "runner invalid":
        changes["runner_summary"] = {"valid": False, "invalid_reasons": ["runner error"]}
    elif case == "runner nan":
        changes["runner_summary"] = {"valid": True, "invalid_reasons": [], "power_w": math.nan}
    elif case == "strict divergence":
        changes["strict_divergences"] = 1
    elif case == "delta nan":
        changes["delta_by_batch"] = deltas(math.nan)
    elif case == "delta short":
        changes["delta_by_batch"] = deltas() | {4: [0.03] * (PER_BATCH - 1)}
    elif case == "party rejected":
        parties["fp32"] = party_dir(root, "x", backend="math", dtype="fp32", exit_problems=["bad"])
    elif case == "party exit nonzero":
        parties["fp32"] = party_dir(root, "x", backend="math", dtype="fp32", returncode=1)
    elif case == "party drift":
        drifted = readback("math") | {"allow_tf32": True}
        parties["fp32"] = party_dir(root, "x", backend="math", dtype="fp32", end=drifted)
    elif case == "party missing":
        del parties["fp32"]
    elif case == "bf16 ran as fp32":
        parties["bf16"] = party_dir(root, "x", backend="math", dtype="fp32")
    elif case == "fp32 party not math":
        parties["fp32"] = party_dir(root, "x", backend="mem_efficient", dtype="fp32")
    elif case == "bf16 backend not the recorded one":
        # exit.json names mem_efficient, but the read-backs show flash enabled.
        parties["bf16"] = party_dir(root, "x", backend="mem_efficient", dtype="bf16")
        for label in ("start", "end"):
            (parties["bf16"] / f"{label}.json").unlink()
            support.write_json(parties["bf16"] / f"{label}.json", readback("flash"))
    elif case == "no exit record":
        (parties["fp32"] / "exit.json").unlink()
    record = calibrate(tmp_path, parties, **changes)
    assert record["valid"] is False
    assert record["invalid"]
    assert record["epsilon"] is None
    if case == "runner invalid":
        assert "measurement runner: runner error" in record["invalid"]
    if case == "runner nan":
        assert "runner_summary_repr" in record


def test_an_epsilon_equal_to_the_maximum_is_refused(tmp_path, parties, monkeypatch):
    monkeypatch.setattr(harness, "epsilon_from_max", lambda maximum: maximum)
    record = calibrate(tmp_path, parties)
    assert record["epsilon"] is None
    assert "calibration epsilon did not round strictly above the positive maximum" in record[
        "invalid"
    ]


# --- loading the registered calibration through the real harness ------------------------------


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True)


def test_the_loader_uses_the_harness_provenance_checks(tmp_path, parties, monkeypatch):
    repo = tmp_path / "results"
    repo.mkdir()
    git(repo, "init", "-q")
    calibrate(tmp_path, parties)
    (repo / "calibration.json").write_bytes((tmp_path / "calibration.json").read_bytes())
    identity = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    git(repo, "add", "calibration.json")
    git(repo, *identity, "commit", "-qm", "calibration")
    sha = git(repo, "rev-parse", "HEAD").strip()

    # An inherited GIT_DIR must not choose the repository the provenance is read from.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-the-result-repository"))
    loaded = support.load_registered_calibration(repo, "calibration.json", sha, 0.26)
    assert loaded["commit"] == sha and loaded["record"]["epsilon"] == 0.26
    assert harness.calibration_problems(loaded, 0.26) == []
    monkeypatch.delenv("GIT_DIR")

    with pytest.raises(ValueError, match="does not validate against the signed epsilon"):
        support.load_registered_calibration(repo, "calibration.json", sha, 0.25)
    with pytest.raises(ValueError, match="full sha"):
        support.load_registered_calibration(repo, "calibration.json", sha[:12], 0.26)

    # A commit that is not an ancestor of HEAD does not count.
    git(repo, "checkout", "-q", "--orphan", "other")
    git(repo, *identity, "commit", "-qm", "unrelated")
    with pytest.raises(ValueError, match="not an ancestor"):
        support.load_registered_calibration(repo, "calibration.json", sha, 0.26)


def test_a_parent_outside_pytest_can_finish_a_party(tmp_path):
    """A calibration driver is a plain process: tests/b1 is not on its path, and the evidence
    directory's parent may not exist yet. Found by the first GPU probe launch, 2026-12-05."""
    driver = (
        "import sys\n"
        "from scripts import b1_run_support as s\n"
        "assert 'harness' not in sys.modules\n"
        f"p = s.launch_party({str(REPO)!r}, 'scripts.b1_party_fixtures:forward', [],"
        f" evidence={str(tmp_path / 'new' / 'party')!r}, backend='math', dtype='fp32',"
        " cuda_visible_devices='')\n"
        f"s.finish_party(p, {str(tmp_path / 'new' / 'party')!r}, backend='math', dtype='fp32')\n"
    )
    env = support.party_environment(REPO, "") | {"PYTHONPATH": str(REPO)}
    run = subprocess.run([sys.executable, "-c", driver], cwd=REPO, env=env, capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert exit_record(tmp_path / "new" / "party")["problems"] == []


def test_load_harness_refuses_another_module_named_harness(tmp_path, monkeypatch):
    impostor = tmp_path / "harness.py"
    impostor.write_text("")
    monkeypatch.delitem(sys.modules, "harness")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ImportError, match="resolved to"):
        support.load_harness()
    monkeypatch.delitem(sys.modules, "harness")

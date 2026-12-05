import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import measurement


def fixture_environment(directory, online="1", limit="60.00", processes=""):
    adapter = directory / "ACAD"
    adapter.mkdir(exist_ok=True)
    (adapter / "type").write_text("Mains\n")
    (adapter / "online").write_text(f"{online}\n")

    def fake_query(program, query, format_flag):
        assert program == "nvidia-smi" and format_flag == "--format=csv,noheader,nounits"
        if query == f"--query-gpu={measurement.GPU_FIELDS}":
            return f"Fixture GPU, 595.99.02, 39, 210, 210, 405, {limit}\n"
        assert query == f"--query-compute-apps={measurement.PROCESS_FIELDS}"
        return processes

    return measurement.capture_environment(query=fake_query, supplies=directory)


def write_fixture(directory):
    directory.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as supply:
        environment = fixture_environment(Path(supply))
    raw = directory / "samples.jsonl"
    with raw.open("x") as file:
        for warmup, ttft, intervals in [(True, 99, [88, 77]), (False, 20, [2, 3]), (False, 25, [4, 5])]:
            row = {"warmup": warmup, "metrics": {"ttft_ms": ttft, "itl_ms": intervals}}
            file.write(json.dumps(row, sort_keys=True) + "\n")
    return measurement.write_summary(directory, {
        "fixture": True,
        "git_sha": "0" * 40,
        "git_dirty": False,
        "preregistration_sha": "0" * 40,
        "preregistration_file": None,
        "command_line": ["python", "scripts/test_measurement.py", "--write-fixture"],
        "workload_command_line": ["fixture"],
        "timestamp_utc": "2000-01-01T00:00:00.000000+00:00",
        "python": "3.12.16",
        "pytorch": "fixture",
        "cuda": "fixture",
        "model_id": "fixture/synthetic",
        "model_revision": "0" * 40,
        "dtype": "fp32",
        "prompt_tokens": 128,
        "output_tokens": 3,
        "concurrency": 1,
        "warmup": 1,
        "n": 2,
        "expected_power_limit_w": 60,
        "environment_start": environment,
        "environment_end": environment,
        "metrics": measurement.summarize(raw, n=2, warmup=1),
        "raw_samples": raw.name,
    }, ["synthetic fixture, never a counted measurement"])


class MeasurementTests(unittest.TestCase):
    def test_probe_and_idle_check(self):
        with TemporaryDirectory() as temporary:
            snapshot = fixture_environment(Path(temporary))
            self.assertEqual(snapshot["clocks_mhz"], {"graphics": 210, "sm": 210, "memory": 405})
            self.assertEqual(measurement.environment_errors(snapshot, 60), [])
            snapshot = fixture_environment(Path(temporary), "0", "75", "42, worker, 123\n")
            self.assertEqual(snapshot["other_gpu_processes"][0]["pid"], 42)
            self.assertEqual(measurement.environment_errors(snapshot, 60), [
                "AC offline", "current power limit differs from 60 W", "other GPU compute processes present",
            ])
            with self.assertRaises(ValueError):
                fixture_environment(Path(temporary), limit="[N/A]")

    def test_wrapper_locks_before_executing_and_preserves_arguments(self):
        with TemporaryDirectory() as temporary:
            fake = Path(temporary) / "flock"
            fake.write_text("#!/bin/sh\n[ \"$1 $2\" = '--exclusive 9' ] && echo locked\n")
            fake.chmod(0o755)
            wrapper = Path(__file__).with_name("with_gpu_lock.sh")
            result = subprocess.run(
                ["bash", wrapper, "printf", "command %s\n", "two words"],
                check=True, capture_output=True, text=True,
                env={**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}"},
            )
            self.assertEqual(result.stdout.splitlines(), ["locked", "command two words"])
            fake.write_text("#!/bin/sh\nexit 1\n")
            result = subprocess.run(["bash", wrapper, "echo", "unexpected"], capture_output=True,
                                    env={**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}"})
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, b"")

    def test_result_contains_spread_and_preserves_failed_attempt(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "result"
            summary = write_fixture(directory)
            result = json.loads(summary.read_text())
            self.assertEqual(result["metrics"], {
                "ttft_ms": {"p50": 20, "p95": 25, "sample_count": 2},
                "itl_ms": {"p50": 3, "p95": 5, "sample_count": 4},
            })
            self.assertFalse(result["valid"])
            self.assertTrue(result["invalid_reasons"])
            raw = directory / result["raw_samples"]
            with self.assertRaisesRegex(ValueError, "expected 1 warm-up and 3 measured"):
                measurement.summarize(raw, n=3, warmup=1)
            with self.assertRaises(FileExistsError):
                measurement.write_summary(directory, {}, [])
            self.assertEqual(len(raw.read_text().splitlines()), 3)

    def test_failed_workload_keeps_partial_samples_and_final_snapshot(self):
        from argparse import Namespace

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = fixture_environment(root)
            args = Namespace(
                run_id="partial", prereg=Path("method.md"), prereg_sha="0" * 40,
                model="fixture", revision="0" * 40, dtype="bf16", prompt_tokens=2,
                output_tokens=2, concurrency=1, warmup=0, n=2, power_w=60,
                command=[sys.executable, "-c", (
                    "import os; from pathlib import Path; "
                    "Path(os.environ['BELLOWS_SAMPLES']).write_text('partial\\n'); raise SystemExit(1)"
                )],
            )
            previous = Path.cwd()
            try:
                os.chdir(root)
                with (
                    patch.object(measurement, "require_gpu_lock") as lock,
                    patch.object(measurement, "command_output", side_effect=["a" * 40, ""]),
                    patch.object(measurement, "capture_environment", return_value=snapshot),
                    patch.object(measurement, "verify_preregistration"),
                    patch.dict(sys.modules, torch=Namespace(__version__="fixture", version=Namespace(cuda="13.2"))),
                ):
                    self.assertEqual(measurement.run_workload(args), 1)
                    self.assertEqual(lock.call_count, 2)
                directory = root / "results/partial"
                result = json.loads((directory / "summary.json").read_text())
                self.assertFalse(result["valid"])
                self.assertEqual(result["environment_end"], snapshot)
                self.assertEqual((directory / "samples.jsonl").read_text(), "partial\n")
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--write-fixture"]:
        print(write_fixture(Path(sys.argv[2])))
    else:
        unittest.main()

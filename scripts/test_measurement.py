from contextlib import contextmanager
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


def fake_sampler(rows):
    @contextmanager
    def sampler(path):
        path.write_text(rows)
        yield
    return sampler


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
                    patch.object(measurement, "dynamic_boost_active", return_value=False),
                    patch.object(measurement, "power_sampler", fake_sampler("t, 60.00, 41.2\n")),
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

    def test_in_run_power_samples_catch_dynamic_boost(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "power.csv"
            path.write_text("t0, 60.00, 2.3\nt1, 60.00, 59.8\n")
            self.assertEqual(measurement.power_sample_errors(path, 60), [])
            # Shape of the 2026-12-05 load test: idle at 60 W, Boost lifts it mid-run.
            path.write_text("t0, 60.00, 2.3\nt1, 70.01, 71.0\nt2, 75.00, 75.6\nt3, 60.00, 9.6\n")
            self.assertEqual(measurement.power_sample_errors(path, 60),
                             ["in-run power limit left 60 W (max 75 W)"])
            path.write_text("")
            self.assertEqual(measurement.power_sample_errors(path, 60), ["no in-run power samples"])
            path.write_text("t0, [N/A], 2.3\n")
            self.assertTrue(measurement.power_sample_errors(path, 60)[0].startswith("unreadable"))

    def test_dynamic_boost_probe_requires_a_known_state(self):
        calls = []

        def fake_run(stdout, code):
            def run(args, capture_output, text, timeout):
                calls.append(args)
                return subprocess.CompletedProcess(args, code, stdout=stdout)
            return run

        self.assertTrue(measurement.dynamic_boost_active(run=fake_run("active\n", 0)))
        self.assertFalse(measurement.dynamic_boost_active(run=fake_run("inactive\n", 3)))
        self.assertFalse(measurement.dynamic_boost_active(run=fake_run("failed\n", 3)))
        for stdout in ["", "unknown\n", "activating\n"]:
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                measurement.dynamic_boost_active(run=fake_run(stdout, 4))
        self.assertEqual(calls[0], ["systemctl", "is-active", "nvidia-powerd"])

    def test_power_sampler_lifecycle(self):
        scripts = {
            "steady": "while true; do echo 't, 60.00, 40'; sleep 0.05; done",
            "dies": "echo 't, 60.00, 40'; exit 0",
            "silent": "exit 1",
        }
        for name, body in scripts.items():
            with TemporaryDirectory() as temporary:
                root = Path(temporary)
                fake = root / "nvidia-smi"
                fake.write_text(f"#!/bin/sh\n{body}\n")
                fake.chmod(0o755)
                csv_path = root / "power.csv"
                with patch.dict(os.environ, PATH=f"{root}:{os.environ['PATH']}"):
                    def run():
                        with measurement.power_sampler(csv_path, ready_timeout_s=2):
                            import time
                            time.sleep(0.3)
                    if name == "steady":
                        run()
                        self.assertEqual(measurement.power_sample_errors(csv_path, 60), [])
                        self.assertGreater(len(csv_path.read_text().splitlines()), 1)
                    elif name == "dies":
                        with self.assertRaisesRegex(RuntimeError, "exited early"):
                            run()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "no sample"):
                            run()

    def test_run_is_invalid_and_workload_skipped_when_boost_active_or_limit_moves(self):
        from argparse import Namespace

        for boost, rows, reason in [
            (True, "t, 60.00, 1\n", "start: nvidia-powerd is active"),
            (False, "t, 60.00, 1\nt, 75.00, 75\n", "run: in-run power limit left 60 W (max 75 W)"),
        ]:
            with TemporaryDirectory() as temporary:
                root = Path(temporary)
                marker = root / "ran"
                snapshot = fixture_environment(root)
                args = Namespace(
                    run_id="boost", prereg=Path("method.md"), prereg_sha="0" * 40,
                    model="fixture", revision="0" * 40, dtype="bf16", prompt_tokens=2,
                    output_tokens=2, concurrency=1, warmup=0, n=2, power_w=60,
                    command=[sys.executable, "-c", (
                        "import json, os; from pathlib import Path; "
                        f"Path({str(marker)!r}).touch(); "
                        "row = json.dumps({'warmup': False, 'metrics': {'ttft_ms': 1}}); "
                        "Path(os.environ['BELLOWS_SAMPLES']).write_text(row + '\\n' + row + '\\n')"
                    )],
                )
                previous = Path.cwd()
                try:
                    os.chdir(root)
                    with (
                        patch.object(measurement, "require_gpu_lock"),
                        patch.object(measurement, "command_output", side_effect=["a" * 40, ""]),
                        patch.object(measurement, "capture_environment", return_value=snapshot),
                        patch.object(measurement, "verify_preregistration"),
                        patch.object(measurement, "dynamic_boost_active", return_value=boost),
                        patch.object(measurement, "power_sampler", fake_sampler(rows)),
                        patch.dict(sys.modules, torch=Namespace(__version__="fixture", version=Namespace(cuda="13.2"))),
                    ):
                        self.assertEqual(measurement.run_workload(args), 1)
                    result = json.loads((root / "results/boost/summary.json").read_text())
                    self.assertFalse(result["valid"])
                    self.assertTrue(any(r.startswith(reason) for r in result["invalid_reasons"]), result)
                    self.assertEqual(marker.exists(), not boost)
                finally:
                    os.chdir(previous)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--write-fixture"]:
        print(write_fixture(Path(sys.argv[2])))
    else:
        unittest.main()

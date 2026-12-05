from contextlib import contextmanager
from datetime import datetime, timedelta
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


T0 = datetime(2026, 12, 5, 13, 0, 0)


def stamped(*limits, step_ms=200):
    """CSV rows in nvidia-smi's format, step_ms apart from T0."""
    return "".join(
        f"{(T0 + timedelta(milliseconds=step_ms * i)).strftime(measurement.NVSMI_TIME)[:-3]}, {limit:.2f}, 40.0\n"
        for i, limit in enumerate(limits)
    )


def fake_sampler(rows):
    @contextmanager
    def sampler(path, window):
        path.write_text(rows)
        window.update(observed=[[0.0, 1], [0.05, 2], [0.12, 3]], start_s=0.01)
        yield
        window.update(end_s=0.1, rows_at_end=2)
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
                    patch.object(measurement, "boost_activated_since", return_value=False),
                    patch.object(measurement, "power_sampler", fake_sampler(stamped(60, 60))),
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
            path.write_text(stamped(60, 60))
            self.assertEqual(measurement.power_sample_errors(path, 60), [])
            # Shape of the 2026-12-05 load test: idle at 60 W, Boost lifts it mid-run.
            path.write_text(stamped(60, 70.01, 75, 60))
            self.assertEqual(measurement.power_sample_errors(path, 60),
                             ["in-run power limit left 60 W (max 75 W)"])
            path.write_text("")
            self.assertEqual(measurement.power_sample_errors(path, 60), ["no in-run power samples"])
            for bad in ["t0, 60.00, 2.3\n", "2026/12/05 13:00:00.000, [N/A], 2.3\n", "NVML error\n"]:
                path.write_text(bad)
                self.assertTrue(measurement.power_sample_errors(path, 60)[0].startswith("unreadable"), bad)
            # A partial last row is ignored, not misread.
            path.write_text(stamped(60) + "2026/12/05 13:00")
            self.assertEqual(measurement.power_sample_errors(path, 60), [])

    def test_power_samples_must_cover_the_workload_without_gaps(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "power.csv"
            path.write_text(stamped(*[60] * 17))
            # 3 s workload on the monotonic clock; a row seen every 0.2 s.
            steady = {"start_s": 0.1, "end_s": 3.0, "rows_at_end": 16, "observed": [[0.2 * i, i + 1] for i in range(17)]}
            self.assertEqual(measurement.power_sample_errors(path, 60, steady), [])
            # Review probe: rows seen at 0, 2.8, 2.8, 3.05 s with tidy 0.5 s stamps.
            # Row totals look fine; the 2.8 s with nothing seen must not.
            burst = {"start_s": 0.0, "end_s": 3.0, "rows_at_end": 3, "observed": [[0.0, 1], [2.8, 2], [2.8, 3], [3.05, 4]]}
            path.write_text(stamped(60, 60, 60, 60, step_ms=500))
            self.assertIn("no power sample seen for 2800 ms during the workload (limit 1500 ms)",
                          measurement.power_sample_errors(path, 60, burst))
            # One row then silence: nothing after the end.
            stalled = {"start_s": 0.1, "end_s": 3.0, "rows_at_end": 1, "observed": [[0.0, 1]]}
            self.assertIn("power samples do not bracket the workload",
                          measurement.power_sample_errors(path, 60, stalled))
            # Review probe on 1c35f70: one row recorded on both sides of the run.
            same_row = {"start_s": 0.1, "end_s": 3.0, "rows_at_end": 1, "observed": [[0.0, 1], [3.1, 1]]}
            self.assertIn("power observations do not name distinct rows",
                          measurement.power_sample_errors(path, 60, same_row))
            # Review probe on 76c1376: the watcher sees, late, a row written
            # before the workload returned. It must not count as the after-row.
            lagged = {"start_s": 0.1, "end_s": 3.0, "rows_at_end": 2,
                      "observed": [[0.0, 1], [1.4, 2], [3.2, 2]]}
            self.assertIn("power samples do not bracket the workload",
                          measurement.power_sample_errors(path, 60, {**lagged, "observed": [[0.0, 1], [3.2, 2]]}))
            # A backward wall-clock step makes the stamps go backwards: refuse.
            path.write_text(stamped(60, 60) + stamped(60))
            errors = measurement.power_sample_errors(path, 60, steady)
            self.assertTrue(any("backwards" in error for error in errors), errors)
            path.write_text(stamped(60, 60, step_ms=3200))
            errors = measurement.power_sample_errors(path, 60, steady)
            self.assertTrue(any("ms gap" in error for error in errors), errors)
            self.assertEqual(measurement.power_sample_errors(path, 60, {}),
                             ["power sampling did not span the workload"])

    def test_boost_activation_time_comes_from_systemd_monotonic_stamp(self):
        def fake_run(stdout, code=0):
            def run(args, capture_output, text, timeout):
                self.assertEqual(args[:3], ["systemctl", "show", "nvidia-powerd"])
                return subprocess.CompletedProcess(args, code, stdout=stdout, stderr="")
            return run

        self.assertFalse(measurement.boost_activated_since(100.0, run=fake_run("21740610\n")))
        self.assertTrue(measurement.boost_activated_since(100.0, run=fake_run("100500000\n")))
        for stdout, code in [("", 0), ("n/a\n", 0), ("5\n", 1)]:
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                measurement.boost_activated_since(100.0, run=fake_run(stdout, code))

    def test_dynamic_boost_probe_requires_a_known_state(self):
        calls = []

        def fake_run(stdout, code, stderr=""):
            def run(args, capture_output, text, timeout):
                calls.append(args)
                return subprocess.CompletedProcess(args, code, stdout=stdout, stderr=stderr)
            return run

        self.assertTrue(measurement.dynamic_boost_active(run=fake_run("active\n", 0)))
        self.assertFalse(measurement.dynamic_boost_active(run=fake_run("inactive\n", 3)))
        self.assertFalse(measurement.dynamic_boost_active(run=fake_run("failed\n", 3)))
        for stdout, code, stderr in [("", 4, ""), ("unknown\n", 4, ""), ("activating\n", 3, ""),
                                     ("inactive\n", 1, "Failed to connect to bus"), ("active\n", 1, "")]:
            with self.assertRaisesRegex(ValueError, "indeterminate"):
                measurement.dynamic_boost_active(run=fake_run(stdout, code, stderr))
        self.assertEqual(calls[0], ["systemctl", "is-active", "nvidia-powerd"])

    def test_power_sampler_lifecycle(self):
        row = "date '+%Y/%m/%d %H:%M:%S.%N' | cut -c1-23 | sed 's/$/, 60.00, 40.0/'"
        scripts = {
            "steady": (f"while true; do {row}; sleep 0.05; done", None),
            "dies": (f"{row}; exit 0", "exited early"),
            "silent": ("exit 1", "no sample"),
            "stalls": (f"{row}; sleep 30", "stalled"),
            "stderr only": ("echo 'NVML: driver not loaded' >&2; sleep 30", "no sample"),
            "garbage": ("echo 'Unknown Error'; sleep 30", "unreadable"),
        }
        for name, (body, failure) in scripts.items():
            with self.subTest(name), TemporaryDirectory() as temporary:
                root = Path(temporary)
                fake = root / "nvidia-smi"
                fake.write_text(f"#!/bin/sh\n{body}\n")
                fake.chmod(0o755)
                csv_path = root / "power.csv"
                window = {}
                with patch.dict(os.environ, PATH=f"{root}:{os.environ['PATH']}"):
                    def run():
                        with measurement.power_sampler(csv_path, window, interval_ms=50, ready_timeout_s=1):
                            import time
                            time.sleep(0.3)
                    if failure is None:
                        run()
                        self.assertEqual(measurement.power_sample_errors(csv_path, 60, window, 50), [])
                    else:
                        with self.assertRaisesRegex((RuntimeError, ValueError), failure):
                            run()

    def test_run_is_invalid_and_workload_skipped_when_boost_active_or_limit_moves(self):
        from argparse import Namespace

        for boost, rows, reason in [
            (True, stamped(60, 60), "start: nvidia-powerd is active"),
            (False, stamped(60, 75), "run: in-run power limit left 60 W (max 75 W)"),
            ([False, True], stamped(60, 60), "end: nvidia-powerd is active"),
            ([False, False, "flicker"], stamped(60, 60), "end: nvidia-powerd was activated during the run"),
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
                        patch.object(measurement, "dynamic_boost_active",
                                     side_effect=boost[:2] if isinstance(boost, list) else [boost] * 2),
                        patch.object(measurement, "boost_activated_since",
                                     return_value=isinstance(boost, list) and "flicker" in boost),
                        patch.object(measurement, "power_sampler", fake_sampler(rows)),
                        patch.dict(sys.modules, torch=Namespace(__version__="fixture", version=Namespace(cuda="13.2"))),
                    ):
                        self.assertEqual(measurement.run_workload(args), 1)
                    result = json.loads((root / "results/boost/summary.json").read_text())
                    self.assertFalse(result["valid"])
                    self.assertTrue(any(r.startswith(reason) for r in result["invalid_reasons"]), result)
                    self.assertEqual(marker.exists(), boost is not True)
                finally:
                    os.chdir(previous)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--write-fixture"]:
        print(write_fixture(Path(sys.argv[2])))
    else:
        unittest.main()

"""Run the same B1 pytest cases against clean HEAD and each committed mutant."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


@dataclass(frozen=True)
class Gate:
    status: int
    tests: tuple
    failures: tuple
    incomplete: bool


def git(root, *args, capture=False):
    return subprocess.run(["git", "-C", root, *args], check=True, capture_output=capture, text=True).stdout


@contextmanager
def scratch_checkout(root, commit):
    with TemporaryDirectory(prefix="bellows-mutant-", dir="/tmp") as directory:
        scratch = Path(directory) / "checkout"
        git(root, "worktree", "add", "--detach", "--quiet", scratch, commit)
        try:
            yield scratch
        finally:
            git(root, "worktree", "remove", "--force", scratch)


def run_gate(scratch, tests, gpu, timeout):
    report = scratch.parent / "gate.xml"
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    env["PYTHONPATH"] = str(scratch / "src")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", *tests],
        cwd=scratch, env=env, timeout=timeout, capture_output=True, text=True,
    )
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    if not report.is_file():
        return Gate(result.returncode, (), (), True)
    cases = ElementTree.parse(report).findall(".//testcase")
    names = tuple((case.attrib["classname"], case.attrib["name"]) for case in cases)
    failures = tuple(case.attrib["name"] for case in cases if case.find("failure") is not None)
    incomplete = any(case.find("error") is not None or case.find("skipped") is not None for case in cases)
    return Gate(result.returncode, names, failures, incomplete)


def test_mutants(root, commit, patches, tests, gpu, timeout):
    with scratch_checkout(root, commit) as scratch:
        print(f"Baseline {commit}", flush=True)
        baseline = run_gate(scratch, tests, gpu, timeout)
    if baseline.status or baseline.incomplete or baseline.failures or not baseline.tests:
        raise RuntimeError("the original gate must pass with every selected case executed")

    killed = 0
    for patch in patches:
        print(f"Mutant {patch}", flush=True)
        try:
            with scratch_checkout(root, commit) as scratch:
                git(scratch, "apply", "--check", "--", root / patch)
                git(scratch, "apply", "--", root / patch)
                result = run_gate(scratch, tests, gpu, timeout)
        except (subprocess.SubprocessError, ElementTree.ParseError) as error:
            print(f"INVALID {patch}: {error}")
            continue
        if result.tests != baseline.tests or result.incomplete or result.status not in {0, 1}:
            print(f"INVALID {patch}: gate cases changed, skipped, or could not run")
        elif result.status == 1 and result.failures:
            killed += 1
            print(f"KILLED {patch}: {', '.join(result.failures)}")
        elif result.status == 0 and not result.failures:
            print(f"SURVIVED {patch}")
        else:
            print(f"INVALID {patch}: inconsistent pytest verdict")
    print(f"Mutation score: {killed}/{len(patches)}")
    return int(killed != len(patches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="run the isolated CPU validation suite")
    parser.add_argument("--gpu", action="store_true", help="run a GPU gate under with_gpu_lock.sh")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per pytest invocation")
    parser.add_argument("tests", nargs="*", help="B1 pytest paths or node IDs relative to the repo")
    args = parser.parse_args()
    if args.timeout < 1 or (args.fixture and (args.tests or args.gpu)) or (not args.fixture and not args.tests):
        parser.error("select --fixture or supply B1 test paths, and use a positive timeout")
    if any(path.startswith("-") or Path(path).is_absolute() or ".." in Path(path).parts for path in args.tests):
        parser.error("provide only repo-relative pytest paths or node IDs")
    if args.gpu:
        from measurement import require_gpu_lock

        require_gpu_lock()
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel", capture=True).strip())
    if git(root, "status", "--porcelain", capture=True):
        parser.error("run mutants from a clean checkout containing the committed patches")
    commit = git(root, "rev-parse", "HEAD", capture=True).strip()
    directory = Path("tests/mutants")
    tests = args.tests
    if args.fixture:
        directory /= "fixtures"
        tests = [str(directory / "test_gate.py")]
    patches = sorted(patch.relative_to(root) for patch in (root / directory).glob("[0-9]*-*.patch"))
    if not patches:
        parser.error(f"no committed mutants found in {directory}")
    try:
        return test_mutants(root, commit, patches, tests, args.gpu, args.timeout)
    except (RuntimeError, subprocess.SubprocessError, ElementTree.ParseError) as error:
        print(f"INVALID baseline: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

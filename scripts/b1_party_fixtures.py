"""Entry points for scripts/test_b1_run_support.py: parties that behave, and parties that break
the launch contract in the ways the launcher must catch. Never used by a counted run."""

import threading
import time


def forward(arguments):
    """A party that runs a small fp32 matmul and returns."""
    import torch

    torch.ones(8, 8) @ torch.ones(8, 8)


def enable_tf32(arguments):
    """Changes the arithmetic policy during its run."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True


def exit_early(arguments):
    """Ends the process instead of returning, before the end read-back."""
    raise SystemExit(0)


def linger(arguments):
    """Returns while a worker thread is still running; the worker would change the policy after
    an end read-back."""
    def late():
        time.sleep(0.5)
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True

    threading.Thread(target=late, name="late-worker").start()

"""ADR-007: transformers is a test oracle only. Nothing under src/ may import it.

Adopted from the unmerged 2026-12-05 scaffolding, which matched only lines beginning with
`import transformers` / `from transformers`. This version parses the code, so it also catches
imports inside functions, `importlib.import_module("transformers...")` and
`__import__("transformers")`.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = "transformers"


def _is_forbidden(name):
    return name == FORBIDDEN or name.startswith(FORBIDDEN + ".")


def _offences(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names if _is_forbidden(a.name))
        elif isinstance(node, ast.ImportFrom) and node.module and _is_forbidden(node.module):
            yield node.module
        elif isinstance(node, ast.Call) and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if called in ("import_module", "__import__") and _is_forbidden(first.value):
                    yield first.value


def test_src_does_not_import_transformers():
    offenders = {
        str(p.relative_to(SRC)): sorted(set(_offences(ast.parse(p.read_text(encoding="utf-8")))))
        for p in SRC.rglob("*.py")
    }
    assert {k: v for k, v in offenders.items() if v} == {}


def test_the_check_catches_each_form():
    # Guards the guard: each form must be reported.
    for code in (
        "import transformers",
        "import transformers.models.qwen3 as q",
        "from transformers import AutoModel",
        "def f():\n    from transformers.models import qwen3",
        "import importlib\nimportlib.import_module('transformers')",
        "__import__('transformers.models')",
    ):
        assert list(_offences(ast.parse(code))), code
    assert not list(_offences(ast.parse("import transformers_extra\nimport torch")))

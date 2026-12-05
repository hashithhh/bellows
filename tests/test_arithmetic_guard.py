"""Bellows code never changes torch's arithmetic settings (docs/prereg/B1.md §5, D7).

The B1 launcher pins them in every party's process before the model loads and reads them back
after the run. If `src/bellows` changed one in between (say inside a context manager that
restores it), the read-back would not show it. This guard reads the source instead.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "bellows"

# Attributes that change the maths when assigned (torch 2.15).
ASSIGNED = {
    "allow_tf32",
    "fp32_precision",
    "allow_bf16_reduced_precision_reduction",
    "allow_fp16_reduced_precision_reduction",
}
# Functions that change it when called.
CALLED = {
    "set_float32_matmul_precision",
    "allow_fp16_bf16_reduction_math_sdp",
    "enable_flash_sdp",
    "enable_mem_efficient_sdp",
    "enable_math_sdp",
    "enable_cudnn_sdp",
    "sdpa_kernel",
    "sdp_kernel",
    "use_deterministic_algorithms",
    "_set_sdp_priority_order",
}


def name_of(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def violations(source, filename="<src>"):
    """(line, what) for every place `source` changes an arithmetic setting."""
    found = []
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            found += [(node.lineno, name_of(t)) for t in targets if name_of(t) in ASSIGNED]
        elif isinstance(node, ast.Call):
            name = name_of(node.func)
            if name in CALLED or (name or "").startswith("_set_sdp_use_"):
                found.append((node.lineno, name))
            elif name == "setattr" and len(node.args) >= 2:
                attr = node.args[1]
                if isinstance(attr, ast.Constant) and attr.value in ASSIGNED:
                    found.append((node.lineno, f"setattr {attr.value}"))
    return found


@pytest.mark.parametrize(
    "source",
    [
        "torch.backends.cuda.matmul.allow_tf32 = True",
        "torch.backends.cuda.matmul.fp32_precision = 'tf32'",
        "torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False",
        "torch.set_float32_matmul_precision('high')",
        "torch.backends.cuda.enable_flash_sdp(True)",
        "with sdpa_kernel(SDPBackend.FLASH_ATTENTION):\n    pass",
        "with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]):\n    pass",
        "torch._C._set_sdp_use_flash(True)",
        "setattr(torch.backends.cuda.matmul, 'allow_tf32', True)",
        "torch.use_deterministic_algorithms(True)",
    ],
)
def test_the_guard_sees_each_kind_of_change(source):
    assert violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "print(torch.backends.cuda.matmul.allow_tf32)",  # reading is fine
        "F.scaled_dot_product_attention(q, k, v, is_causal=True)",
        "x = model(ids)",
    ],
)
def test_the_guard_allows_reading_and_using(source):
    assert violations(source) == []


def test_src_bellows_never_changes_arithmetic_settings():
    found = [
        f"{path.relative_to(SRC.parent)}:{line}: {what}"
        for path in sorted(SRC.rglob("*.py"))
        for line, what in violations(path.read_text(), str(path))
    ]
    assert found == [], "B1.md §5 (D7): the launcher sets these, Bellows code never does"

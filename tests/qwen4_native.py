"""Assemble the public Qwen4 source profile for board-free operator tests."""
import atexit
from functools import cache
import json
import os
from pathlib import Path
import shutil
import tempfile

import pytest


def runtime_source(text, *, qwen4):
    """Select the build profile before extracting snippets for mock-queue tests."""
    flag = "RHINOFORGE_QWEN4_RUNTIME"
    active, parents, lines = True, [], []
    for line in text.splitlines(keepends=True):
        if line in (f"#if defined({flag})\n", f"#if !defined({flag})\n"):
            parents.append(active)
            active = active and (qwen4 if "!defined" not in line else not qwen4)
        elif line == f"#else // {flag}\n":
            active = parents[-1] and not active
        elif line == f"#endif // {flag}\n":
            active = parents.pop()
        elif active:
            lines.append(line)
    assert not parents, "Unterminated runtime-profile branch"
    return "".join(lines)


@cache
def native_root():
    path = os.environ.get("QWEN4_RUNTIME_ROOT")
    if not path:
        pytest.skip("Set QWEN4_RUNTIME_ROOT to the Qwen4 SDK package")
    sdk = Path(path).resolve()
    source = Path(__file__).resolve().parents[1] / "src"
    manifest = json.loads((source / "qwen4_runtime/sources.json").read_text())
    root = Path(tempfile.mkdtemp(prefix="qwen4-public-test-"))
    atexit.register(shutil.rmtree, root)
    for destination, origin in manifest["files"].items():
        output = root / "src" / destination
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(runtime_source((source / origin).read_text(), qwen4=True))
    for name in ("rhinoOpLib_current.ref", "rhinoOpLib_current.ref.kernels"):
        assert (sdk / "ops" / name).is_file(), sdk
        (root / "src" / name).symlink_to(sdk / "ops" / name)
    return root

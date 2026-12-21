"""Assemble the public Qwen4 source profile for board-free operator tests."""
import atexit
from functools import cache
import json
import os
from pathlib import Path
import shutil
import tempfile

import pytest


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
        output.symlink_to(source / origin)
    for name in ("rhinoOpLib_current.ref", "rhinoOpLib_current.ref.kernels"):
        assert (sdk / "ops" / name).is_file(), sdk
        (root / "src" / name).symlink_to(sdk / "ops" / name)
    return root

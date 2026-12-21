"""Assemble the public Qwen4 source profile for board-free operator tests."""
import atexit
from functools import cache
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
    root = Path(tempfile.mkdtemp(prefix="qwen4-public-test-"))
    atexit.register(shutil.rmtree, root)
    (root / "src").mkdir()
    for entry in source.iterdir():
        (root / "src" / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    for name in ("rhinoOpLib_current.ref", "rhinoOpLib_current.ref.kernels"):
        assert (sdk / "ops" / name).is_file(), sdk
        (root / "src" / name).symlink_to(sdk / "ops" / name)
    return root

"""Locate the isolated runtime used by Qwen4 register and operator tests."""
import os
from pathlib import Path

import pytest


def native_root():
    path = os.environ.get("QWEN4_NATIVE_SOURCE")
    if not path:
        pytest.skip("Set QWEN4_NATIVE_SOURCE to the prepare_qwen4_native.sh output")
    root = Path(path)
    assert (root / "src/rhinoOpLib_current.ref").is_file(), root
    return root

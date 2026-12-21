"""CPU tests for Qwen4 lexical reads under worker and I/O errors."""

import errno
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rpu_backend import _cpp_ext
from rpu_backend.adapters.qwen4_moe.ngram_embedding import PleTable


@pytest.fixture
def lexical_table(tmp_path, monkeypatch):
    rows = PleTable.HEADS * 8
    monkeypatch.setattr(PleTable, "ROWS", rows)
    meta = dict(
        eos_token_id=248044,
        layer_multipliers=[3, 5, 7],
        ngram_heads_vocab_sizes=[8] * PleTable.HEADS,
        ngram_heads_offsets=list(range(0, rows, 8)),
        weight_scale=0.5,
        total_rows=rows,
        head_dim=PleTable.WIDTH,
        dtype="F8_E4M3",
    )
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    codes = np.arange(rows * PleTable.WIDTH, dtype=np.uint8).reshape(rows, -1) % 64
    codes[:, 0] = np.arange(rows, dtype=np.uint8) % 127
    codes.tofile(tmp_path / "ple_ngram_fp8.bin")

    def open_table(factory):
        monkeypatch.setattr(_cpp_ext, "Qwen4RowReader", factory, raising=False)
        return PleTable(tmp_path)

    return open_table


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.ENOMEM])
def test_startup_resource_error_uses_mapped_rows_once(lexical_table, code):
    attempts = []

    def exhausted(lanes):
        attempts.append(lanes)
        raise OSError(code, "reader startup")

    with lexical_table(exhausted) as table:
        history = table.initial
        for start in (0, 128):
            tokens = list(range(start, start + 128))
            indices, expected_history = table.indices(tokens, history)
            expected = table.lut[table.table[indices]].reshape(len(tokens), -1)
            rows, history = table.lookup(tokens, history)
            np.testing.assert_array_equal(rows.numpy(), expected)
            assert history == expected_history
        assert len(attempts) == 1 and table.prefetch_tiles == 1


@pytest.mark.parametrize("failure", [OSError(errno.EPERM, "thread policy"), RuntimeError("reader bug")])
def test_unrelated_startup_exceptions_propagate(lexical_table, failure):
    def broken(lanes):
        raise failure

    with lexical_table(broken) as table, pytest.raises(type(failure)) as caught:
        table.lookup(range(128), table.initial)
    assert caught.value is failure


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.ENOMEM, errno.EIO])
def test_read_error_never_switches_to_mmap(lexical_table, code):
    class Reader:
        def __init__(self, lanes):
            pass

        def read(self, *args):
            return code

    with lexical_table(Reader) as table, pytest.raises(OSError) as caught:
        table.lookup(range(128), table.initial)
    assert caught.value.errno == code


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker limits")
def test_native_reader_needs_no_extra_thread_on_eagain(tmp_path):
    """Limit only the child process, then use the real production binding."""
    from torch.utils.cpp_extension import load

    entry = tmp_path / "reader.cpp"
    entry.write_text("""
#include "qwen4_ple_rows.cpp"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    bind_qwen4_ple(m);
    m.def("thread_error", [] {
        try {
            std::thread([] {}).join();
            return 0;
        } catch (const std::system_error& error) {
            return error.code().value();
        }
    });
}
""")
    module = load(
        name="qwen4_host_ple",
        sources=[str(entry)],
        build_directory=str(tmp_path),
        extra_include_paths=[str(Path(__file__).resolve().parents[1] / "src/ops")],
    )
    with pytest.raises(ValueError, match="reader lanes"):
        module.Qwen4RowReader(0)

    check = """
import errno
import hashlib
import importlib
import resource
import sys
import numpy as np
import torch

native = importlib.import_module(sys.argv[1])
codes = np.arange(256, dtype=np.uint8).reshape(2, 128)
codes.tofile('codes.bin')
ids = np.array([1, 0, 1], dtype=np.int64)
lut = np.arange(256, dtype=np.uint16) * 3
output = np.empty((len(ids), 128), dtype=np.uint16)
with open('codes.bin', 'rb') as data:
    for limited in (False, True):
        if limited:
            _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
            resource.setrlimit(resource.RLIMIT_NPROC, (0, hard))
            # A privileged runner may be exempt from RLIMIT_NPROC.
            error = native.thread_error()
            if not error:
                sys.exit(77)
            assert error == errno.EAGAIN
        else:
            assert not native.thread_error()
        reader = native.Qwen4RowReader(3)
        output.fill(0)
        assert reader.read(data.fileno(), ids, lut, output, len(codes)) == 0
        np.testing.assert_array_equal(output, lut[codes[ids]])
        del reader
"""
    result = subprocess.run([sys.executable, "-c", check, module.__name__], cwd=tmp_path, timeout=60)
    if result.returncode == 77:
        pytest.skip("Process is exempt from the worker limit")
    result.check_returncode()


def test_local_table_checks_identity_and_keeps_readers_in_sync(lexical_table, tmp_path, monkeypatch):
    from rpu_backend.adapters.qwen4_moe import ngram_embedding

    original = tmp_path / "ple_ngram_fp8.bin"
    local = tmp_path / "local.bin"
    data = original.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    meta = tmp_path / "ple_ngram_meta.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()), sha256=digest)))
    monkeypatch.setattr(ngram_embedding, "PLE_SHA256", digest)
    with lexical_table(None) as old:
        expected, history = old.lookup([4, 7, 9], old.initial)
    local.write_bytes(data)
    original.write_bytes(bytes(len(data)))
    with PleTable(tmp_path, ple_file=local) as staged:
        actual, updated = staged.lookup([4, 7, 9], staged.initial)
        assert Path(staged.stream.name) == local
        assert history == updated
        np.testing.assert_array_equal(expected.numpy(), actual.numpy())
    local.write_bytes(data[::-1])
    with pytest.raises(ValueError, match="PLE table"):
        PleTable(tmp_path, ple_file=local)


def test_parallel_reader_handles_one_token_and_reuses_pool(lexical_table, tmp_path, monkeypatch):
    class Reader:
        def __init__(self, lanes):
            self.calls = 0
            assert 1 <= lanes <= 16

        def read(self, fd, indices, lut, output, rows):
            import os
            self.calls += 1
            data = np.frombuffer(os.pread(fd, rows * 128, 0), dtype=np.uint8).reshape(rows, 128)
            output[:] = lut[data[indices]]
            return 0

    with lexical_table(None) as reference:
        expected = [reference.lookup(ids, reference.initial) for ids in ([4], [4, 7], range(128))]
    monkeypatch.setattr(_cpp_ext, "Qwen4RowReader", Reader, raising=False)
    with PleTable(tmp_path, parallel_ple=True) as table:
        pool = table.parallel_reader()
        for ids, (values, past) in zip(([4], [4, 7], range(128)), expected):
            actual, history = table.lookup(ids, table.initial)
            assert history == past
            np.testing.assert_array_equal(actual.numpy(), values.numpy())
        assert table.parallel_reader() is pool and pool.calls == 3

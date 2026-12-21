"""The delivery branch builds Qwen4 directly from one source tree."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def test_branch_build_uses_one_source_tree_and_launch_13():
    cmake = (ROOT / 'CMakeLists.txt').read_text()
    native = (ROOT / 'src/CMakeLists.txt').read_text()
    assert not (ROOT / 'src/qwen4_runtime').exists()
    assert 'RHINOFORGE_BUILD_QWEN4' not in cmake
    assert 'add_subdirectory(src)' in cmake
    assert 'find_package(rhino_launch 1.3.0 EXACT CONFIG REQUIRED)' in native
    assert 'install(TARGETS rpu_backend' in cmake
    assert 'configure_file(' not in native and 'FetchContent' not in native
    lock = json.loads((ROOT / 'release/runtime-dependencies.json').read_text())
    assert lock['profile'] == 'qwen4-r45'
    assert lock['launch_kernel']['version'] == '1.3.0'
    assert lock['op_abi_epoch'] == 3
    assert set(lock['artifacts']) == {'rhino_ops_main'}
    for source in (ROOT / 'src').rglob('*'):
        if source.is_file():
            assert 'RHINOFORGE_QWEN4_RUNTIME' not in source.read_text(), source


def test_branch_source_list_is_explicit_and_local():
    import re
    cmake = (ROOT / 'src/CMakeLists.txt').read_text()
    sources = re.findall(r'^    "([^"$]+\.cpp)"$', cmake, re.MULTILINE)
    assert sources and len(sources) == len(set(sources))
    assert any('qwen4' in name for name in sources)
    for source in sources:
        assert not Path(source).is_absolute() and '..' not in Path(source).parts
        assert (ROOT / 'src' / source).is_file()


def test_qwen4_runtime_rejects_other_adapters_without_importing_them(monkeypatch):
    import pytest
    from rpu_backend import _cpp_ext
    from rpu_backend.runtime import UnsupportedModelError, registry
    monkeypatch.setattr(_cpp_ext, 'runtime_profile', 'qwen4-r45', raising=False)
    monkeypatch.setattr(registry, '_discover_plugins_once', lambda: pytest.fail('must reject before discovery'))
    with pytest.raises(UnsupportedModelError, match='default Launch 1.2'):
        registry.get_adapter('Qwen3ForCausalLM')
    assert registry.get_adapter('Qwen4MoeForConditionalGeneration').__name__ == 'Qwen4MoeAdapter'


def test_default_runtime_keeps_existing_adapter_lookup(monkeypatch):
    from rpu_backend import _cpp_ext
    from rpu_backend.runtime import registry
    monkeypatch.delattr(_cpp_ext, 'runtime_profile', raising=False)
    adapter = object()
    monkeypatch.setitem(registry.ADAPTERS, 'ExistingModel', adapter)
    assert registry.get_adapter('ExistingModel') is adapter


def test_qwen4_sidecar_binds_names_to_the_sealed_asset(tmp_path):
    import subprocess
    source = tmp_path / 'manifest.cpp'
    source.write_text(r'''
#include "rpu_kernel_manifest.h"
#include <cassert>
int main() {
    const std::string digest = rpu_payload_identity::sha256("abc");
    const std::string header = "rhinoforge-kernels-v2\nasset-size=3\nasset-sha256=";
    const auto valid = header + digest + "\nqwen4_kernel\n";
    assert(rpu_kernel_manifest::load_from_text_or_path(valid, 3, digest).count("qwen4_kernel"));
    const auto reject = [&](const std::string& text, size_t size) {
        try { rpu_kernel_manifest::load_from_text_or_path(text, size, digest); }
        catch (const std::runtime_error&) { return; }
        assert(false);
    };
    reject(valid, 4);
    reject(header + std::string(64, '0') + "\nqwen4_kernel\n", 3);
    reject(valid + "qwen4_kernel\n", 3);
    reject("rhinoforge-kernels-v1\nasset-size=3\nqwen4_kernel\n", 3);
}
''')
    binary = tmp_path / 'manifest'
    subprocess.run(['c++', '-std=c++17', '-I', str(ROOT / 'src/core'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)

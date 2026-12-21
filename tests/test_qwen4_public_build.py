"""The Qwen4 build is explicit and cannot change the default Launch 1.2 build."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def test_qwen4_build_is_opt_in_and_uses_public_source():
    cmake = (ROOT / 'CMakeLists.txt').read_text()
    assert 'option(RHINOFORGE_BUILD_QWEN4' in cmake
    assert 'if(RHINOFORGE_BUILD_QWEN4)' in cmake
    assert 'add_subdirectory(src/qwen4_runtime)' in cmake
    qwen4 = (ROOT / 'src/qwen4_runtime/CMakeLists.txt').read_text()
    assert 'find_package(rhino_launch 1.3.0 EXACT CONFIG REQUIRED)' in qwen4
    assert 'git archive' not in qwen4
    assert 'FetchContent' not in qwen4
    assert 'configure_file(' not in qwen4
    assert 'RHINOFORGE_QWEN4_RUNTIME=1' in qwen4
    assert 'RHINOFORGE_QWEN4_RUNTIME' not in (ROOT / 'src/CMakeLists.txt').read_text()
    assert '1.2.0' == json.loads((ROOT / 'release/runtime-dependencies.json').read_text())['launch_kernel']['version']
    assert 'qwen4_decode_graph.cpp' not in (ROOT / 'src/CMakeLists.txt').read_text()


def test_qwen4_source_manifest_has_no_external_inputs():
    source_root = ROOT / 'src'
    manifest = json.loads((source_root / 'qwen4_runtime/sources.json').read_text())
    assert manifest['sources']
    for destination, source in manifest['files'].items():
        assert not Path(destination).is_absolute() and '..' not in Path(destination).parts
        assert not Path(source).is_absolute() and '..' not in Path(source).parts
        assert (source_root / source).is_file(), source
    for source in manifest['sources']:
        assert source in manifest['files']
    assert not any(p.startswith('fused/') for p in manifest['sources'])


def test_qwen4_shares_common_implementations():
    source_root = ROOT / 'src'
    manifest = json.loads((source_root / 'qwen4_runtime/sources.json').read_text())
    abi_tables = {
        'core/rpu_graph_program_contracts.h',
        'core/rpu_grouped_linear_tiling.h',
        'ops/rpu_linear_tiling.h',
    }
    for destination, source in manifest['files'].items():
        if (source_root / destination).is_file() and destination not in abi_tables:
            assert source == destination, f'Common implementation duplicated: {destination}'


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
    subprocess.run(['c++', '-std=c++17', '-DRHINOFORGE_QWEN4_RUNTIME=1', '-I', str(ROOT / 'src/qwen4_runtime/core'),
                    '-I', str(ROOT / 'src/core'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_mock_sources_select_only_the_qwen4_profile():
    from qwen4_native import runtime_source
    text = ('shared\n#if !defined(RHINOFORGE_QWEN4_RUNTIME)\nlegacy\n'
            '#else // RHINOFORGE_QWEN4_RUNTIME\nqwen4\n'
            '#endif // RHINOFORGE_QWEN4_RUNTIME\n#if EXISTING_FEATURE\n'
            'existing\n#endif\n')
    assert runtime_source(text, qwen4=True) == 'shared\nqwen4\n#if EXISTING_FEATURE\nexisting\n#endif\n'
    assert runtime_source(text, qwen4=False) == 'shared\nlegacy\n#if EXISTING_FEATURE\nexisting\n#endif\n'

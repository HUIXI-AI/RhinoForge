<div align="center">

<a href="https://github.com/HUIXI-AI/RhinoVLA"><img src="https://raw.githubusercontent.com/HUIXI-AI/RhinoVLA/3bfdbbfe8370be42f3a936eec616d065219e1825/assets/huixi_logo_cropped.png" alt="Huixi Intelligence" height="72" /></a>

# RhinoForge

**PyTorch inference and model deployment for Rhino RPU**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

**English** | [简体中文](README.md)

</div>

RhinoForge exposes Rhino RPU as `torch.rpu`. It combines
model adapters, fused model runtimes, graph capture and replay, SPM memory
management, multi-core execution, offline quantization, and a model-porting
template in one PyTorch backend.

The distribution name is `rhinoforge`; the Python import remains
`rpu_backend`.

**This is a Qwen4-35B-A3B delivery branch, not a general runtime upgrade for main.**
The default build uses Launch 1.3 and R45 operators. Follow the [Qwen4 guide](examples/internal/qwen4/README.md)
with the branch SDK in a separate installation. Other models stay on `main`, Launch 1.2 and their existing assets.
Their code and documentation remain as development context; only Qwen4 is delivered on this branch.

The current stable release is **v1.3.0** (branch `release/1.3`); its code is identical to `main`.
`main` will not be updated until 2.0.0 is released. 2.0.0 is a breaking restructuring and will ship with an upgrade guide.

## Highlights

- **PyTorch integration:** use the device through the standard custom-device path
  and `torch.rpu` APIs.
- **Model deployment:** run text, vision-language, vision, and VLA profiles
  through model-specific adapters and TOML examples.
- **Extensible runtime:** reuse the public fused-model, graph, SPM, multi-core,
  batch, and adapter mechanisms when porting another model.
- **Profile-scoped support:** every status is tied to an exact checkpoint,
  precision, input envelope, configuration, and runtime asset set.

## AI-assisted model porting

The checked-in [`rhinoforge-port` skill](.agents/skills/rhinoforge-port/SKILL.md)
supports two modes. **Assess** produces a read-only capability review with an
outcome and independent certification; **Port** starts only from an accepted,
certified, non-Blocked assessment and loads the applicable public family
playbook. See [Model porting](docs/model_porting.md) for the canonical workflow.

## Examples

[`examples/`](examples/README.md) provides the unified runner and TOML
configurations organized by model for text, image-text, vision components, and
VLA workflows. See the [configuration index](examples/configs/README.md) for
the directory layout, precision choices, and input requirements.

Supply your own model weights and requests. Configurations and runtime admission
checks constrain each checkpoint, precision, core count, and input envelope.

Qwen3 ASR/TTS use dedicated speech entry points. Follow the
[speech guide](docs/qwen3_audio.md) for downloads and commands.

## Quick start

The **platform provider must supply and confirm the board OS, driver, SDK and
matching runtime assets** first. See the recommended SDK version and platform
requirements in the [unified installation, inference and development
guide](docs/getting_started.md):

- [Build from source](docs/getting_started.md#source-build): install Miniconda3,
  create Python 3.12, install dependencies and compile RhinoForge.
- [Use our dependency Conda bundle](docs/getting_started.md#bundle-deploy): download a compatible dependency environment from GitHub Releases,
  then clone and compile RhinoForge.

Both paths use one `RHINOFORGE_ENV` for inference and development. The
public bundle contains Python and third-party dependencies/tools only. RhinoForge
comes from GitHub; the platform supplies the complete SDK, including its
user-space libraries. Launch/operator assets and model weights remain separate.
See the [environment bundle design](docs/environment_bundle.md) for contents and
source-version compatibility.

## Documentation

| Topic | Document |
|---|---|
| v1.2 changes and installation | [Changelog](CHANGELOG.md) · [Upgrade guide](docs/upgrading_1_2.md) |
| Installation, inference and development | [Unified guide](docs/getting_started.md) |
| Speech recognition and synthesis | [Qwen3 ASR/TTS](docs/qwen3_audio.md) |
| Examples | [Example directory and entry points](examples/README.md) |
| Restricted Launch and operator assets | [Restricted runtime assets](docs/runtime_assets.md) |
| Model checkpoints | [Model assets](docs/model_assets.md) |
| Runtime and TOML parameters | [Runtime configuration](docs/runtime_config.md) |
| Model execution, testing, and profiling | [Run and debug models](docs/model_testing.md) |
| Proportionate validation | [Model validation policy](docs/validation_policy.md) |
| Runtime design | [Architecture](docs/architecture.md) |
| Python and C++ APIs | [API reference](docs/api_reference.md) |
| Port another model | [Model porting](docs/model_porting.md) |
| Offline quantization | [Quantization](docs/quantization.md) |
| Report a vulnerability | [Security policy](SECURITY.md) |
| Contribute | [Contributing](CONTRIBUTING.md) |

## Access and support

- Runtime assets (Rhino Launch and the operator libraries), the R1 SDK and hardware products: contact business@rhino.auto.
- Technical questions and defects: open an issue in this repository.

## License

RhinoForge source code is licensed under the
[Apache License 2.0](LICENSE). Model checkpoints, Rhino Launch, the main and
expansion operator assets, and other third-party materials are governed by their own terms
and are not licensed by this repository's `LICENSE` file.

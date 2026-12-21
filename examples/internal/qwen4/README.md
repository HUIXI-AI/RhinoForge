# Qwen4-35B-A3B 纯文本推理

本示例使用单张 R1、TP8、单条输入、FP16 激活和 RTN INT4 G128 路由专家，按贪心策略生成文本。只接受下述固定快照的转换结果。图片、多轮前缀复用及草稿推理不在示例范围内。

## 用公开源码编译后端

只需此仓库和 `RhinoForge-runtime-qwen4-r45-sdk-20261221-linux-aarch64.tar.gz`，无需内网 backend 或 Launch 源码。SDK 包包含 Launch 1.3 头文件、动态库、CMake 配置，以及固定的 R45 算子和清单，**不含 `rpu_backend.so`**。按运行资产的既有交付渠道获取该包。

在 R1 的 Python 3.12 / PyTorch 2.10 环境，先核对压缩包的 `.sha256`，解压到新的可执行目录，再核对包内 `SHA256SUMS`。不要覆盖已有 v1.2.0 安装。下面的路径变量只是供命令引用，不改变其他进程的库路径：

```bash
QWEN4_RUNTIME=/absolute/path/to/RhinoForge-runtime-qwen4-r45-sdk-20261221-linux-aarch64
(cd "$QWEN4_RUNTIME" && sha256sum -c SHA256SUMS)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 cmake -S . -B build-qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DRHINOFORGE_BUILD_QWEN4=ON \
  -DPython3_EXECUTABLE="$(command -v python)" \
  -DCMAKE_PREFIX_PATH="$QWEN4_RUNTIME"
cmake --build build-qwen4 --target rpu_backend --parallel 8
python examples/run.py --config examples/internal/qwen4/r45.toml --check-config
```

产物为 `build-qwen4/rpu_backend/rpu_backend.so`。配置阶段校验 SDK 的 Launch 版本、动态库、算子及清单与 `release/qwen4-runtime-dependencies.json` 一致；不接受旧 v1.2.0 包或混合组件。

`RHINOFORGE_BUILD_QWEN4` 默认关闭。其他模型继续用原有命令、原有构建目录、Launch 1.2 和 `release/runtime-dependencies.json` 指定的旧算子。不要在同一构建目录切换两种后端，不要将 Qwen4 的库路径写进系统全局配置。

## 准备权重

下载 [Qwen 官方 FP8 快照](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)，保留 33 个分片、索引、配置及 tokenizer-compat 目录。源文件约 60 GB，另预留转换空间。转换目录必须是新目录。

```bash
export FP8=/path/to/fp8
export MODEL=/path/to/converted
python python/rpu_backend/quant/qwen4_rtn_int4.py --src "$FP8" --dst "$MODEL" --group 128 --threads 8
```

## 执行

在有设备权限并持有设备锁的独立进程运行。不要把以下环境变量写入全局配置。合成权重可先验证连续解码和图重放。实际生成使用 TOML 中的提示词和长度，可直接编辑副本。可选的 `input.expert_cache` 必须是同一转换目录在板端生成的 N32K32 缓存，省略时在加载阶段打包。设置 `run.optimize_m1 = true` 启用基础单请求优化。

```bash
TORCH_LIB=$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")')
env -u RPU_KERNEL_LIB_PATH_EXPANSION \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PWD/python:$PWD" \
  RHINO_LAUNCH_ROOT="$QWEN4_RUNTIME" \
  LD_LIBRARY_PATH="$QWEN4_RUNTIME/lib:$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  RPU_BACKEND_SO="$PWD/build-qwen4/rpu_backend/rpu_backend.so" \
  RPU_KERNEL_LIB_PATH="$QWEN4_RUNTIME/ops/rhinoOpLib_current.ref" \
  python examples/run.py --config examples/internal/qwen4/r45.toml --model "$MODEL"
```

上述环境变量仅对该子进程生效。实际运行仍须持有本机约定的所有设备锁，并有设备访问权限。Qwen4 后端仅支持 Qwen4；运行其他模型请启动使用默认后端的新进程。

查看 `run.output_dir` 下的 `report.json`。其中 `text` 是最后一次生成结果，`output_ids` 是生成的词元编号，`generation_runs` 含每轮耗时和图统计。重复测试前指定新的输出目录。


## R45 组合优化

[r45.toml](r45.toml) 启用十个完整注意力层的 W8 投影，并保留 W4 专家。配置同时开启合图、GDN 状态驻留、Top512 筛选、KV 列分片与索引预取等 R45 优化。默认 [m1.toml](m1.toml) 保留原有 W4 路径，各实验开关默认关闭。

使用同一转换目录执行，无需重新下载或量化权重。沿用上节包含独立运行环境的完整命令；
运行原 W4 路径时，只将其中的配置改为 `examples/internal/qwen4/m1.toml`。

输入长度会影响实际选路。部分 KV 和索引优化从位置 8192 起生效，短问答无法覆盖这些路径。报告中的 `private_m1_totals` 记录实际驻留与索引计数。混合精度可能改变生成内容，性能对照须保持注意力精度、提示词和输出预算一致。

可选的 `w8_expert_layers` 或 `full_w8` 需要原始 FP8 目录 `input.expert_fp8_source`，且不能与 `combined_m1` 同时启用。`initial_gdn`、`short_full_index` 和 `serial_ple` 仍保持默认关闭。它们分别涉及特定长序列区间、短预算和显式 PLE 文件，使用前查看 TOML 中的依赖说明。

本公开构建的 R45 源码基线为 `484f5769551cd8783b15f20211e84ee948da1083`，统一算子库 SHA-256 为 `91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096`。Launch 仍为 1.3。模型盘若挂载为 noexec，需要把生成的动态库放入允许执行的文件系统，并调整运行时路径。

## 主机回归检查

部分测试检查公开源码中 Qwen4 构建配置的共享参数布局和配套算子库。

```bash
QWEN4_RUNTIME_ROOT="$QWEN4_RUNTIME" python -m pytest -q tests/test_qwen4*.py
```

## 公开源码构建验证（2026-12-21）

使用上述 SDK 压缩包解压出的依赖，在 R1 上从公开源码编译后端；编译记录不引用内网
backend 或 Launch 源码。默认后端另行使用 Launch 1.2 编译。通用源码共享，
Launch／算子接口差异由构建目标的编译宏隔离，两套依赖和编译输出分开。

共享重构移除了 81 份同名源码副本和 6 份未使用的头文件，专用源码文件从 113 个减至
26 个。Qwen4 直接编译 75 个源文件，默认后端编译 107 个；下表为共享重构后的实机回归。

| 路径 | 实机检查 | 结果 |
|---|---|---|
| Qwen4 W4，`optimize_m1=true` | 49 词元提示、128 词元输出，连续 3 次 | 每次输出与原 R45 后端逐词元一致；图条目固定为 8 |
| Qwen4 R45 组合优化 | 固定 8K 输入、32 词元输出，连续 3 次 | 每次输出与原 R45 后端逐词元一致；图条目固定为 19，私有 SPM 无残留 |
| 默认后端 + Launch 1.2 + 旧算子 | Qwen3-4B FP16，连续 3 次生成 | 与重构前后端逐词元一致；图条目固定为 2 |

三条路径均保持图缓存不变量、重放计数递增、零重新捕获。Qwen4 定向主机检查 41 项、旧路径主机检查 31 项、
治理测试 54 项及公开 CI 静态检查通过。配置检查拒绝新旧 SDK 交叉使用，
也拒绝 Launch 1.3 搭配旧算子。SDK 包内不含预编译后端。

这是构建与代表性推理回归，未重新测试全部模型、长度和精度组合。下节性能数据来自此前
R45 移植验证，不是本次三轮冒烟测试的性能结论。

## R45 跟进历史验证（2026-12-21）

在单张 R1、TP8、Python 3.12 / PyTorch 2.10 上，以本目录指定的 FP8 快照转换得到的 RTN G128 absmax 权重验证。Qwen4 主机测试 400 项通过，仓库治理测试 54 项及公开 CI 静态检查通过。

原 W4 路径使用 49 词元中文提示、128 词元输出，预热 2 次、正式运行 5 次；生成正常中文，平均解码 51.98 词元/秒，图条目固定为 8，无重新捕获。

组合优化使用 `scripts/perf/qwen4_bench.py` 的 `load_cases("8k")` 固定输入，将输出预算设为 32，禁用 EOS 提前停止。两组都使用十个完整注意力层 W8、W4 专家、`optimize_m1` 和 `compact_top512`；优化组再开启 `r45.toml` 的组合开关。每组独立进程，2 次预热加 5 次正式运行，排除加载和预热耗时。

| 指标 | 组合开关关闭 | 组合开关开启 |
|---|---:|---:|
| 预填充吞吐（词元/秒） | 1192.39 | 1178.12 |
| 解码吞吐（词元/秒） | 40.54 | 49.93 |
| 5 次生成总耗时（秒） | 38.187 | 37.891 |

解码吞吐提高约 23.1%；该短输出场景主要耗时在预填充，端到端耗时仅下降约 0.8%。这是同一 R45 运行库内的开关对照，不是与 R14/main 的跨版本测速。全部 7 组输出逐词元相同。优化组正式运行的图条目和构建数固定为 19，重放计数增长，重新捕获和驱逐均为零，`invariant_ok` 为真；驻留计数包含 210 步，结束后无残留占用。

本轮未验证全 W8 专家、MTP、共享前缀和 32K 以上上下文。8K 输入没有触发长序列零尾裁剪，相关索引计数为零，不能据此声称更长序列优化已完成实机验证。

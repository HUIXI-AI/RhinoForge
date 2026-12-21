# Qwen4-35B-A3B 纯文本推理

本示例使用单张 R1、TP8、单条输入、FP16 激活和 RTN INT4 G128 路由专家，按贪心策略生成文本。只接受下述固定快照的转换结果。图片、多轮前缀复用及草稿推理不在示例范围内。

## 准备原生后端

在 RhinoForge 根目录执行。需要可读取源分支 `perf/qwen4-m1-r45-20261221` 的 rpu_backend 仓库，以及该提交指定的 rhino-launch-kernel 子模块仓库。脚本从本地 Git 对象提取固定的 R45 运行时、统一算子库和 Launch 1.3 源码，并使用当前 RhinoForge 树的 Qwen4 原生实现。现有 Launch 1.2 模型继续使用默认构建。切换运行时须启动新进程。

```bash
scripts/prepare_qwen4_native.sh /path/to/rpu_backend /path/to/rhino-launch-kernel ../native
```

以下命令在 R1 的 Python 3.12、PyTorch 2.10 环境运行。若分开准备源码，将生成的 native 目录与 RhinoForge 并排复制到板端。

```bash
export NATIVE="$(realpath ../native)"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH="$PWD/python:$PWD"
(cd "$NATIVE/third_party/rhino-launch-kernel" && python build.py --build-type Release --build-mode onboard)
cmake -S "$NATIVE" -B "$NATIVE/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python)" -DBUILD_CONFORMANCE=OFF
cmake --build "$NATIVE/build" --target rpu_backend --parallel 8
python examples/run.py --config examples/internal/qwen4/m1.toml --check-config
python scripts/perf/qwen4_bench.py --check-fixtures
```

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
export RHINO_LAUNCH_ROOT="$NATIVE/third_party/rhino-launch-kernel/builds/release/onboard/install"
export LD_LIBRARY_PATH="$RHINO_LAUNCH_ROOT/lib:$(python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RPU_BACKEND_SO="$NATIVE/build/rpu_backend/rpu_backend.so"
export RPU_KERNEL_LIB_PATH="$NATIVE/src/rhinoOpLib_current.ref"
python scripts/perf/qwen4_m1_synthetic.py --case chain --position 4096
python examples/run.py --config examples/internal/qwen4/m1.toml --model "$MODEL"
```

查看 `run.output_dir` 下的 `report.json`。其中 `text` 是最后一次生成结果，`output_ids` 是生成的词元编号，`generation_runs` 含每轮耗时和图统计。重复测试前指定新的输出目录。


## R45 组合优化

[r45.toml](r45.toml) 启用十个完整注意力层的 W8 投影，并保留 W4 专家。配置同时开启合图、GDN 状态驻留、Top512 筛选、KV 列分片与索引预取等 R45 优化。默认 [m1.toml](m1.toml) 保留原有 W4 路径，各实验开关默认关闭。

使用同一转换目录执行，无需重新下载或量化权重。

```bash
python examples/run.py --config examples/internal/qwen4/r45.toml --model "$MODEL"
```

输入长度会影响实际选路。部分 KV 和索引优化从位置 8192 起生效，短问答无法覆盖这些路径。报告中的 `private_m1_totals` 记录实际驻留与索引计数。混合精度可能改变生成内容，性能对照须保持注意力精度、提示词和输出预算一致。

可选的 `w8_expert_layers` 或 `full_w8` 需要原始 FP8 目录 `input.expert_fp8_source`，且不能与 `combined_m1` 同时启用。`initial_gdn`、`short_full_index` 和 `serial_ple` 仍保持默认关闭。它们分别涉及特定长序列区间、短预算和显式 PLE 文件，使用前查看 TOML 中的依赖说明。

R45 固定后端提交为 `484f5769551cd8783b15f20211e84ee948da1083`，统一算子库 SHA-256 为 `91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096`。Launch 仍为 1.3。模型盘若挂载为 noexec，需要把生成的动态库放入允许执行的文件系统，并调整运行时路径。

## 主机回归检查

部分测试检查隔离运行时的共享参数布局和算子库，需先运行准备脚本。

```bash
QWEN4_NATIVE_SOURCE="$NATIVE" python -m pytest -q tests/test_qwen4*.py
```

## R45 跟进验证（2026-12-21）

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

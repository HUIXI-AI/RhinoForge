# Qwen4-35B-A3B 纯文本推理

本示例使用单张 R1、TP8、单条输入、FP16 激活和 RTN INT4 G128 路由专家，按贪心策略生成文本。只接受下述固定快照的转换结果。图片、多轮前缀复用及草稿推理不在示例范围内。

## 准备原生后端

在 RhinoForge 根目录执行。需要可读取源分支 `perf/qwen4-m1-r14-20261215` 的 rpu_backend 仓库，以及该提交指定的 rhino-launch-kernel 子模块仓库。脚本从本地 Git 对象提取固定的 R14 运行时、统一算子库和 Launch 1.3 源码，并使用当前 RhinoForge 树的 Qwen4 原生实现。现有 Launch 1.2 模型继续使用默认构建。切换运行时须启动新进程。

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

在有设备权限并持有设备锁的独立进程运行。不要把以下环境变量写入全局配置。合成权重可先验证连续解码和图重放。实际生成使用 TOML 中的提示词和长度，可直接编辑副本。可选的 `input.expert_cache` 必须是同一转换目录在板端生成的 N32K32 缓存，省略时在加载阶段打包。设置 `run.optimize_m1 = true` 启用 R14 单请求优化。

```bash
export RHINO_LAUNCH_ROOT="$NATIVE/third_party/rhino-launch-kernel/builds/release/onboard/install"
export LD_LIBRARY_PATH="$RHINO_LAUNCH_ROOT/lib:$(python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RPU_BACKEND_SO="$NATIVE/build/rpu_backend/rpu_backend.so"
export RPU_KERNEL_LIB_PATH="$NATIVE/src/rhinoOpLib_current.ref"
python scripts/perf/qwen4_m1_synthetic.py --case chain --position 4096
python examples/run.py --config examples/internal/qwen4/m1.toml --model "$MODEL"
```

查看 `run.output_dir` 下的 `report.json`。其中 `text` 是最后一次生成结果，`output_ids` 是生成的词元编号，`generation_runs` 含每轮耗时和图统计。重复测试前指定新的输出目录。

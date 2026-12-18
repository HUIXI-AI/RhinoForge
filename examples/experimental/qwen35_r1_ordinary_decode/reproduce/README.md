# 复跑 Base 纯文本 W4A16 G128

比较 R1 MAX 八核上的两种 prefill 路径。两组使用相同的 G128 语言权重、输出头和优化解码图。默认 Batch 1、P256、2K 上下文、1,792 步 greedy decode，关闭 EOS 早停。每组两次 64 步预热、两次完整计时，再单独跑精度校验。

## 准备构建和权重

实验需要能在 R1 构建的运行时源码快照 `94bc08f779a84e0851977305187de0db5e43caf2`、对应的 PyTorch 2.10 / Transformers 5.3 环境、Rhino Launch 1.3.0，以及实验用统一算子库。源码快照和运行库按项目的资产流程获取。公开 `main` 的 Qwen3.5 接口与这个快照有差异，公开 FP16 / G32 对照看[报告](../README.md#运行公开文本对照)。  [安装指南](../../../../docs/getting_started.md) · [运行库准备](../../../../docs/runtime_assets.md)

在具有 R1 环境的机器上，按源码快照的构建说明准备 Release Ninja 构建目录并构建 `rpu_backend` 目标。构建脚本从该目录复用实际的编译参数和未修改的对象文件，把变更编译并链接到单独的 `rpu_backend.so`。指定源码本体、构建目录和可执行文件系统上的新目录。补丁只涉及主机运行时的绑定、排程与状态管理。 [运行时补丁](m1_runtime.patch) · [构建脚本](build_runtime.py)

```bash
# 从包含本实验目录的 RhinoForge checkout 根目录执行。
repro="$PWD/examples/experimental/qwen35_r1_ordinary_decode/reproduce"
export BASE_SOURCE=/absolute/path/to/runtime-source
export BASE_BUILD=/absolute/path/to/release-ninja-build
export EXPERIMENT=/absolute/path/to/experiment-build

# 在板端已激活实验 Python 环境并设置 RHINO_LAUNCH_ROOT。
cmake -S "$BASE_SOURCE" -B "$BASE_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRPU_PUBLIC_RELEASE_BUILD=ON \
  -DCMAKE_PREFIX_PATH="$RHINO_LAUNCH_ROOT" -DPython3_EXECUTABLE="$(command -v python)" \
  -DRHINOFORGE_BUILD_HOST_TESTS=OFF -DRHINOFORGE_BUILD_DEVICE_TESTS=OFF
cmake --build "$BASE_BUILD" --target rpu_backend --parallel 4

python "$repro/build_runtime.py" --source "$BASE_SOURCE" --build "$BASE_BUILD" \
  --output "$EXPERIMENT" --jobs 4
```

权重可在工作站离线转换，再把输出目录同步到 R1。浮点父权重为 Qwen3.5-9B-Base 的固定 revision。转换结果应包含 248 个文本投影，输出头从原始浮点参数在板端安装时转换为 G128。激活和 KV 仍为 FP16。

```bash
base_weights=/absolute/path/to/Qwen3.5-9B-Base
g128_weights=/absolute/path/to/Qwen3.5-9B-Base-G128
hf download Qwen/Qwen3.5-9B-Base --revision 68c46c4b3498877f3ef123c856ecfde50c39f404 \
  --local-dir "$base_weights"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$BASE_SOURCE/python" python \
  "$BASE_SOURCE/python/rpu_backend/quant/convert_qwen3_5.py" \
  --src "$base_weights" --dst "$g128_weights" --method w4a16_pgrp --group-size 128
```

## 在 R1 上运行两组对照

在可访问 RPU 的 R1 MAX 会话中设置 `RHINO_LAUNCH_ROOT`、`RPU_KERNEL_LIB_PATH` 和平台环境需要的 `LD_LIBRARY_PATH`。运行入口检查统一 REF SHA-256。若依赖环境的 Python 与当前终端不同，可以设置 `QWEN35_PYTHON`。使用板上约定的 RPU 锁；如路径不同，用 `QWEN35_RPU_LOCK` 指定。

```bash
g128_weights=/absolute/path/to/Qwen3.5-9B-Base-G128
result_dir=/absolute/path/to/result-directory
bash "$repro/run.sh" "$BASE_SOURCE" "$g128_weights" \
  "$EXPERIMENT/rpu_backend.so" "$result_dir"
```

`current.json` 和 `retain.json` 分别记录 TTFT、普通解码吞吐、单步 P95、加载时间和图重放计数。`comparison.json` 要求两组每个完整请求的 token 序列、首尾 logits 和最终 GDN／卷积状态逐位一致。独立校验请求还比较中间位置的完整词表 logits。所有校验只把摘要写入 JSON。需要缩短初次检查时，可追加 `--steps 64 --runs 1 --quality-steps 64`。

TTFT 从已经准备好的文本 token 进入模型开始，到首 token 选出。Decode 统计首 token 之后的逐步执行和选词。完整质量请求的日志可以记录 0、8、64、768 和结束位置的摘要。对应实现和逐组对照入口在 [bench.py](bench.py) 与 [compare.py](compare.py)。


## R1 复跑结果

用本目录重新构建的运行时测得以下结果。板端 G128 的四个权重分片经 SHA-256 核对，与工作站直接转换的分片一致。

| Prefill 路径 | Decode（tok/s） | TTFT（ms） | 单步 P95（ms） | 完整样本数 |
| --- | ---: | ---: | ---: | ---: |
| 原路径 | 30.478 | 130.38 | 33.17 | 2 |
| 保留 G128 图和计划 | 30.473 | 93.55 | 33.20 | 2 |

两组各两次完整计时均输出相同的 1,793 个 token，并与早先的定版轨迹一致。独立 2K 校验中，五处全词表 logits 和最终 GDN／卷积状态逐位一致。测试前后八核均为 1.6 GHz。 [本次复跑数据](reproduction.json)

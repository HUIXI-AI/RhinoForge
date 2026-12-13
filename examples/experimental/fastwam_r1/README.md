# FastWAM 在 R1 上的整链优化与复现

FastWAM LIBERO 双摄策略在 R1 上使用缓存指令时，双专家 W8A16 **9 步实测中位数 483.8 ms**，五次均低于 500 ms。5 步为 **360.9 ms**，10 步为 **514.4 ms**。本目录是固定配置的实验入口，面向板上推理与 Graph 重放验证。

## 板测结果

同一进程用同一份发布权重对照。基线已启用紧凑 K/V、SPM FFN 和 VAE 逐点多核。优化档额外启用投影复用、片上 Q/K RMSNorm 与融合调制。每档交替使用 LIBERO Spatial 第 0 段第 0 帧和固定种子合成样本，预热 2 次，计时 5 次。

| 去噪步数 | 基线中位数 | 优化中位数 | 优化后 5 次范围 |
| --- | ---: | ---: | ---: |
| 5 | 416.9 ms | 360.9 ms | 360.6–361.0 ms |
| 6 | 452.8 ms | 391.3 ms | 390.7–391.8 ms |
| 7 | 489.2 ms | 422.1 ms | 421.8–422.2 ms |
| 8 | 524.4 ms | 453.3 ms | 453.1–456.0 ms |
| 9 | 559.7 ms | 483.8 ms | 483.6–484.4 ms |
| 10 | 595.0 ms | 514.4 ms | 514.0–515.1 ms |

5 步同进程对照中，VAE 与状态投影为 51.9 → 53.0 ms，视觉预填充为 154.9 → 128.5 ms，动作去噪为 210.1 → 179.3 ms，总耗时下降 13.4%。更早的同口径板测中，初版 FP16 10 步为 897.5 ms，缓存布局和调制优化后为 733.2 ms，FP16 4 步为 476.9 ms。双专家 W8A16 5 步在不同轮次先后测到 465.0、419.7 和 360.9 ms。

同精度、同步数的优化前后共 12 对输出，标准化动作和完整反归一化命令均逐位一致。整链构建 126 个 Graph，重放 1,358 次，重捕获 0 次。9 步相对原 10 步 CUDA FP16 参考的标准化动作最大绝对差为 0.01367，5 步为 0.06689。板测覆盖两个离线输入，R1 实机闭环成功率待验证。[逐档汇总](results.json)

计时从已归一化的 `[1,3,224,448]` 双摄输入、8 维状态和 RPU 生成的缓存文本开始，包含 VAE、状态投影、单帧视觉预填充、动作去噪和 `[32,7]` 标准化动作读回。文本编码和以上模型计算均在 RPU 执行。分词、输入归一化、固定初始噪声准备、冷加载和最终反归一化在计时区间之外。独立的 UMT5 FP16 板测中位数为 **152.1 ms**，使用独立的权重驻留状态。新指令编码和动作链分别执行。

## 优化方法和 Roofline

- 双专家各有 300 个块内矩阵权重用每输出通道 INT8 量化，激活和缩放保留 FP16。状态、首帧 VAE、UMT5、输入输出头和时间嵌入走 FP16。[量化与权重布局](graph_linear.py)
- VAE 的逐点操作沿空间行分给 8 核，独立编码从 68.9 降至 52.2 ms。动作侧每次观测只装填一次视觉和文本 K/V，重复去噪只更新 32 个动作 token。时间调制在权重安装或步数配置时在 RPU 计算，VAE 潜变量和按层视觉 K/V 在 RPU 上直接交接。[VAE](fused_vae.py) · [动作](fused_action.py) · [视觉](fused_video.py)
- W8A16 FFN 的两级投影与 tanh GELU 在 SPM 中交接，5 步估计少约 0.505 GiB DDR 读写。QKV 和交叉注意力 K/V 复用投影输入，Q/K 在写回前完成 RMSNorm。归一化、调制和门控残差在片上接续并保留原 FP16 舍入点，5 步估计再少约 0.81 GiB DDR 读写。[线性算子](stable_linear.cpp) · [归一化与调制](native_action_ops.cpp)

下表是片上融合前的 5 步拆分。运算量使用 RPU 实际补齐形状，每次乘加按两次运算。仅权重读带宽下界按标称 150 GiB/s 计算。500 TOPS 对应稀疏 INT8，密集 W8A16 与 FP16 需使用各自的实测吞吐。

| 阶段 | 实测 | 卷积及矩阵运算量 | 权重及系数读入估算 | 仅权重读下界 |
| --- | ---: | ---: | ---: | ---: |
| VAE 与状态 | 68.5 ms | 166 GOps | 0.107 GiB | 0.7 ms |
| 视觉预填充 | 175.1 ms | 1,150 GOps | 4.618 GiB | 30.8 ms |
| 动作去噪 | 221.5 ms | 333 GOps | 4.011 GiB | 26.7 ms |
| UMT5 独立编码 | 152.1 ms | 1,192 GOps | 8.673 GiB | 57.8 ms |

256 MiB DDR→SPM→DDR 微基准按总读写量计为 115.1 GiB/s。两个 `M=32` 动作 W8A16 矩阵乘为 3.0–3.5 TOPS，对应权重折算带宽 43.7–51.0 GiB/s。视觉代表形状为 11.5–14.8 TOPS。整链还包含注意力、激活搬运、核间汇聚和 Graph 提交。现有数据表明融合可降低开销，整链 DDR 是否饱和需硬件计数器确认。[带宽与矩阵乘微基准](roofline_probe.py) · [融合算子对照](targeted_probe.py)

## 复现步骤

### 1. 固定版本与准备资产

- R1 使用 aarch64 Python 3.12.13、PyTorch 2.10.0、RhinoForge 1.3.0.dev0。基准源码为 `9c00d4a72ba4d2428351d808015cf16d3b71328b`。Rhino Launch 1.2.0 ABI 1 和两套算子资产以仓库清单为准。按安装文档准备 R1 环境并保留源构建的 Ninja 目录。板端只复用上游 Python 源码，沿用 RhinoForge 的 Torch 和 Transformers。[安装说明](../../../docs/getting_started.md) · [运行包资产](../../../docs/runtime_assets.md) · [依赖清单](../../../release/runtime-dependencies.json)
- CUDA 参考在独立工作站运行，复现环境使用 Python 3.11、PyTorch 2.7.1+cu126、Transformers 4.53.2。参考脚本按阶段上下卡，曾在 12 GiB CUDA 卡运行。使用 FastWAM 固定源码提交 `7faa71108368fbb3b6885649f112af607427a2d4`。[上游源码与安装说明](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4)
- 将发布模型和统计量放入 `$FASTWAM_ASSETS/fastwam_release/`。将 VAE 和 UMT5 两个 safetensors 放入 `$FASTWAM_ASSETS/DiffSynth-Studio/Wan-Series-Converted-Safetensors/`。将 tokenizer 四个文件放入 `$FASTWAM_ASSETS/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/`。文件名和 SHA-256 见 [资产清单](assets.sha256)。[FastWAM 发布快照](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705) · [Wan safetensors](https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/files) · [UMT5 tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a/google/umt5-xxl)

在工作站和 R1 分别设置绝对路径 `FASTWAM_UPSTREAM`、`FASTWAM_ASSETS`。在各自的 RhinoForge 仓库根目录执行以下命令，确认源码和权重版本。

```bash
EXAMPLE="$PWD/examples/experimental/fastwam_r1"
test "$(git -C "$FASTWAM_UPSTREAM" rev-parse HEAD)" = 7faa71108368fbb3b6885649f112af607427a2d4
(cd "$FASTWAM_ASSETS" && sha256sum -c "$EXAMPLE/assets.sha256")
```

### 2. 在工作站生成两组参考

使用独立 CUDA Python 环境和 FFmpeg。12 GiB 显卡复现时，需要为参考进程预留显存，并使用下方的可扩展分配设置。参考脚本生成合成样本与公开数据样本的十步 CUDA FP16 参考，两组均固定 seed 42、shift 5，并对 UMT5 最后五层使用 FP16 残差缩放。[LIBERO 数据快照](https://huggingface.co/datasets/yuanty/LIBERO-fastwam/tree/ee018b997c430bb12b5bf3c892d744798c5a2f91/lerobot_v30/libero_spatial_no_noops_lerobot)

```bash
set -euo pipefail
export FASTWAM_UPSTREAM FASTWAM_ASSETS
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HOST_STAGE=$(mktemp -d)
cp "$EXAMPLE/libero-fixture.json" "$HOST_STAGE/fixture.json"
dataset="${HF_ENDPOINT:-https://huggingface.co}/datasets/yuanty/LIBERO-fastwam/resolve/ee018b997c430bb12b5bf3c892d744798c5a2f91/lerobot_v30/libero_spatial_no_noops_lerobot"
for camera in image wrist_image; do
  curl -fL --retry 3 "$dataset/videos/observation.images.$camera/chunk-000/file-000.mp4" \
    -o "$HOST_STAGE/$camera.mp4"
  ffmpeg -loglevel error -i "$HOST_STAGE/$camera.mp4" -frames:v 1 "$HOST_STAGE/$camera.png"
done
python "$EXAMPLE/fastwam_reference.py" --device cuda --scaled-umt5 \
  --trace-output "$HOST_STAGE/synthetic-fp16.pt"
python "$EXAMPLE/fastwam_reference.py" --device cuda --scaled-umt5 \
  --fixture "$HOST_STAGE/fixture.json" --trace-output "$HOST_STAGE/libero-fp16.pt"
PYTHONPATH="$FASTWAM_UPSTREAM/src" python "$EXAMPLE/prepare_coefficients.py" \
  "$FASTWAM_ASSETS/fastwam_release/libero_uncond_2cam224_dataset_stats.json" "$HOST_STAGE"
```

将 `synthetic-fp16.pt`、`libero-fp16.pt`、`action-normalization.pt`、`vae-scale.pt` 传到 R1 的实验目录 `R1_STAGE`。参考张量和板上输出保留在该次实验目录。

### 3. 在 R1 构建和运行

在 R1 上设置 `R1_STAGE` 为上一步的绝对路径，`RHINOFORGE_BUILD` 为保留的已编译 Ninja 目录，`FASTWAM_RPU_LOCK` 为设备现有的共享锁文件。按 [运行包路径说明](../../../docs/runtime_assets.md#configure-paths) 配置并导出 `RHINOFORGE_ENV`、`RHINO_LAUNCH_ROOT`、`RPU_KERNEL_LIB_PATH`、`RPU_KERNEL_LIB_PATH_EXPANSION` 以及 `FASTWAM_UPSTREAM`。使用已有的板测 sudo 权限执行脚本。实验目录需有约 3 GiB 可用空间，原权重另存于资产目录。

```bash
set -euo pipefail
export FASTWAM_RPU_LOCK
cp -a "$EXAMPLE/." "$R1_STAGE/"
rf_python="$RHINOFORGE_ENV/bin/python"
"$rf_python" "$R1_STAGE/build_stable_linear.py" "$RHINOFORGE_ENV" "$RHINOFORGE_BUILD"

bash "$R1_STAGE/board-stage.sh" "$R1_STAGE" targeted-probe | tee "$R1_STAGE/targeted-probe.log"
bash "$R1_STAGE/board-stage.sh" "$R1_STAGE" roofline-probe | tee "$R1_STAGE/roofline-probe.log"

wan="$FASTWAM_ASSETS/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
checkpoint="$FASTWAM_ASSETS/fastwam_release/libero_uncond_2cam224.pt"
"$rf_python" "$R1_STAGE/send_weights.py" vae "$FASTWAM_ASSETS" > "$R1_STAGE/vae.weights"
"$rf_python" "$R1_STAGE/send_weights.py" proprio "$FASTWAM_ASSETS" > "$R1_STAGE/proprio.weights"
dd if="$checkpoint" of="$R1_STAGE/action.weights" bs=8M iflag=skip_bytes,count_bytes \
  skip=9999888576 count=2041772046 status=progress
ln -s "$FASTWAM_ASSETS/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl" "$R1_STAGE/umt5-xxl"

bash "$R1_STAGE/board-stage.sh" "$R1_STAGE" fused-text libero-fp16.pt synthetic-fp16.pt \
  < "$wan/models_t5_umt5-xxl-enc-bf16.safetensors" | tee "$R1_STAGE/text.log"

dd if="$checkpoint" bs=8M iflag=skip_bytes,count_bytes skip=313152 count=9999575424 status=progress |
  bash "$R1_STAGE/board-stage.sh" "$R1_STAGE" fused-chain libero-fp16.pt synthetic-fp16.pt \
    --packed-cache --action-precision w8a16 --video-w8a16 --fused-ffn --parallel-vae \
    --compare-blocks --steps 5 6 7 8 9 10 | tee "$R1_STAGE/chain.log"

"$rf_python" "$R1_STAGE/verify_ab.py" "$R1_STAGE/chain.log" "$R1_STAGE" \
  > "$R1_STAGE/reproduced-results.json"
```

构建脚本沿用原 Ninja 编译和链接参数，在 `R1_STAGE/shadow` 生成独立后端。两个专家的权重字节范围和内容由 [动作清单](action-range.json) 与 [视觉清单](video-range.json) 校验。文本阶段退出后释放其设备权重，策略进程复用它生成的两组文本。验证脚本检查两组动作与反归一化命令逐位一致、Graph 有重放且零重捕获，并输出每档的稳态耗时和 500 ms 以内的最高步数。

如需单档 FP16 对照，复用同一条视觉权重管道，推理参数使用 `--packed-cache --action-precision fp16 --steps 10`。如需只复测已优化的 9 步，保留 W8A16、SPM FFN 和多核 VAE 参数，将 `--compare-blocks --steps 5 6 7 8 9 10` 换成 `--fused-blocks --steps 9`。单档结果可查看日志中的 `FASTWAM_R1_CHAIN`。

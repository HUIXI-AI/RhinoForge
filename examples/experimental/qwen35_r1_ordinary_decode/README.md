# Qwen3.5-9B 在 R1 上的普通解码测试

R1 MAX 八核上的 Qwen3.5-9B-Base 纯文本解码，从 FP16 的 **8.482 tok/s** 提升至 W4A16 G128 的 **30.446 tok/s**，同一路径独立复测为 **30.477 tok/s**。后训练版单图加文本在相同输入 token 数下达到 **30.523 tok/s**。这些是特定板端实验构建的实测结果。下方公开配置可复跑同一文本输入的 FP16 和 W4 G32 路径，Base G128 的构建与板测入口见复现说明。 [机器可读数据](results.json) · [Base G128 复现](reproduce/README.md)

## 测试口径

R1 MAX 八核，测量前后核频为 1.6 GHz，Rhino Launch 1.3.0。Batch 1，输入 256 token，逻辑上下文为 2,048，greedy 选词，关闭 EOS 早停。Prefill 产生首 token，随后执行 1,792 次单 token 普通解码，合计输出 1,793 个 token。TTFT 从预处理输入就绪开始，到首 token 可用。Decode 统计首 token 之后的 1,792 步，包含执行和选词。模型加载及 tokenizer 或图像预处理单独处理。FP16 和初始 W4 G32 为两次全长预热、五次正式测量。后续主要优化轮为两次 64 步预热，正式样本数见表。

## Base 纯文本板测

| 历史阶段 | Decode（tok/s） | TPOT（ms/token） | 单步 P95（ms） | TTFT（ms） | 完整样本数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 8.482 | 117.90 | 119.80 | 164.51 | 5 |
| W4A16 RTN G32，含语言输出头 | 22.973 | 43.53 | 44.29 | 96.73 | 5 |
| G32，受检图重放和单步执行复用 | 24.676 | 40.52 | 41.13 | 96.59 | 1 |
| 语言主干和输出头改用 RTN G128 | 26.638 | 37.54 | 38.04 | 102.31 | 1 |
| G128，按投影形状选择分块，融合 GDN 状态更新 | 28.431 | 35.17 | 35.67 | 103.67 | 2 |
| G128，融合部分投影和预处理，GDN 状态及系数驻留 | 30.335 | 32.97 | 33.41 | 129.81 | 2 |
| 保留 G128 prefill 图和计划 | **30.446** | 32.85 | 33.26 | **94.54** | 2 |
| 同一路径独立复测 | **30.477** | 32.81 | 33.22 | 94.35 | 2 |

表中为各轮记录的中位结果，逐项差分应使用同轮对照。W4 路径保留 FP16 激活和 KV，G128 定版包含完整词表输出头。最终同轮 A/B 使用相同 G128 权重、执行二进制和输入。保留 prefill 后，TTFT 从 **130.49 降到 94.54 ms**，同轮 Decode 从 **30.459 到 30.446 tok/s**。此前 TTFT 上涨来自两个可分别观察的变化。G128 prefill 切到每请求构图，后续 decode 模式清理又触发下一请求重新规划。单独切换 decode 模式的隔离实验复现了约 23 ms 的重新规划成本。

沿 FP16 的固定续写历史比较，定版 top-1 一致 **1,787/1,793（99.67%）**。G128 切换阶段的首个输出相对 FP16 的全词表 logits cosine 为 0.97551，MSE 为 0.27410。TTFT 优化的同精度对照生成 1,793 个相同 token，固定轨迹五处完整词表 logits 逐位相同。这些检查覆盖本表的固定输入和采样位置。 [完整数据及逐次吞吐](results.json)

## 后训练版单图加文本

输入一张 448×448 RGB 图，实际为 **196 个视觉 token + 60 个非视觉 token**。语言主干和输出头为 W4A16 G128，KV 为 FP16。ViT 的 27 层块内线性投影使用逐输出通道 INT8，激活和 scale 为 FP16，patch embedding 与 merger 为 FP16。图像张量在计时前驻留 RPU，TTFT 包含 ViT 和语言 prefill。

| 路径 | ViT（ms） | 语言 Prefill（ms） | TTFT（ms） | Decode（tok/s） | TPOT（ms/token） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 后训练版，常规图提交 | 30.36 | 112.37 | 142.73 | 28.112 | 35.57 |
| 后训练版，受检图重放 | **30.38** | **114.17** | **144.55** | **30.523** | **32.76** |
| Base，同图同 token，受检图重放 | 30.34 | 111.49 | 141.82 | 30.498 | 32.79 |

首测使用 inference mode 创建权重，受检图重放绑定需要的张量版本计数缺失。改用 no-grad 后，每次 1,792 步有 1,788 次重放命中，后训练版两次吞吐分别为 30.535 和 30.511 tok/s。同权重同输入的普通路径输出 1,793 个 token 与优化路径一致。

同板全 FP16 固定轨迹上，定版 top-1 为 **1,564/1,793（87.23%）**，平均 cosine **0.96556**，MSE **0.72054**。语言部分固定为 W4 时，仅切换 ViT INT8 与 FP16 的 top-1 为 **1,784/1,793（99.50%）**，平均 cosine **0.999915**，MSE **0.00152**。这组量化检查只覆盖一个图文样本。 [逐次吞吐和精度汇总](results.json)

## 性能分析

典型 M=1 设备 trace 中，W4 投影累计约 29.55 ms/token，MLP 的 Gate、Up、Down 约占 17.6 ms/token。MLP 打包权重和 scale 约 2.49 GB/token，以其设备时间折算约 141.6 GB/s。实际 DDR 流量未经硬件计数器确认，这个比值描述当前投影路径消耗权重数据的速率。2K 上下文末端，八层全注意力累计约 1.14 ms/token，说明该配置应优先减少权重读取和短投影调用的开销。

## 运行公开文本对照

按仓库说明准备 R1 环境和运行库。两份配置内置测试使用的 256 个 INT64 token，内容来自合成技术文本。两份配置的 256 个 token 字节 SHA-256 都是 `a10969c54362c042e6ae278824a471d117f57911482fde01e54ea2fb3fc69edb`。用独立模型缓存将公开 9B alias 绑定到 Base 权重。公开 W4 G32 profile 的输出头精度由该 profile 决定，与历史实验中单独量化的 W4 输出头存在差异。 [安装指南](../../../docs/getting_started.md) · [运行库准备](../../../docs/runtime_assets.md) · [Qwen3.5 模型说明](../../configs/qwen3_5/README.md)

从仓库根目录运行以下命令。缓存路径按环境设置，已有同一快照时可复用。

```bash
export RPU_MODEL_CACHE=/absolute/path/to/qwen35-base-benchmark-cache
base="$RPU_MODEL_CACHE/Qwen3.5-9B"
w4="$RPU_MODEL_CACHE/qwen3_5_quant_ckpts/qwen3_5-9b-w4a16"
stage=examples/experimental/qwen35_r1_ordinary_decode

hf download Qwen/Qwen3.5-9B-Base --revision 68c46c4b3498877f3ef123c856ecfde50c39f404 \
  --local-dir "$base"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python python/rpu_backend/quant/convert_qwen3_5.py \
  --src "$base" --dst "$w4" --method w4a16_pgrp --group-size 32

python examples/run.py --config "$stage/fp16_p256_d1792.toml" --check-config
python examples/run.py --config "$stage/w4a16_g32_p256_d1792.toml" --check-config
python examples/run.py --config "$stage/fp16_p256_d1792.toml"
python examples/run.py --config "$stage/w4a16_g32_p256_d1792.toml"
```

两份公开配置验证了格式和 profile 登记。运行上面命令可按公开入口重新测量，结果取决于实际板端运行时。Base G128 的实验补丁、构建、板测与同精度校验见复现说明。图文表记录对应实验构建的测量和精度。 [Base G128 复现](reproduce/README.md)

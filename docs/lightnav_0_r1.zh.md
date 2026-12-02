# LightNav-0 R1 运行指南

简体中文 | [English](lightnav_0_r1.md)

本适配面向公开模型 `LightOriginsHQ/LightNav-0`，固定使用：

- RhinoForge 分支：`feat/lightnav-0-r1-cache`
- LightNav-0 revision：`826dc5fbfa37afa8293d2e336d329b6ffc0bfb64`
- LightNav 上游源码 commit：`3015508b70fb6e30bbd66701e94c9b916dcb8df8`
- R1 runtime：v1.2.0

模型每次输出 5 个 token：2 个指向 token 和 3 个 RVQ 动作 token。

## 交付配置

| 项目 | 配置 |
|---|---|
| 输入窗口 | 最多 9 帧历史，加 1 帧当前画面 |
| 视觉缓存 | 2 帧一个 tubelet；完整滑窗稳态为 4 命中、1 缺失 |
| 预取 | `prefetch_latest=False`，避免重复计算复制 tubelet |
| 文本精度 | 36 层的 252 个 Attention/MLP 投影全部 W8A16 |
| 视觉精度 | Vision Encoder W8A16，pooler/DeepStack 后处理保持 FP16 |
| 保留 FP16 | 动作输出 head、embedding 和 norm |
| 输出 head | 五位置动作语法，每个位置物理补齐为 1408 行 |
| Decode | 标准自回归生成 5 token |
| 上一请求 token 候选 | 关闭 |
| Graph | 完整窗口建立后安全重绑并复用 Prefill/Decode Graph |

视觉缓存保存每个 tubelet 的 pooler output 和三层 DeepStack 特征。历史命中时直接复用，
当前缺失的 tubelet 才执行 ViT。视觉 embedding 和 M-RoPE 随请求变化，因此文本侧仍对
当前请求执行完整 Prefill；Graph 复用只减少建图和内核调度开销，不复用上一请求的文本
结果。

Text W8 使用输入激活二阶矩校准，Vision W8 使用 1.04 编码器范围。五位置动作语法
head 不使用固定 token bias，输出仍为标准的 5 个动作 token。

## 环境准备

该 GitHub 分支只包含 RhinoForge 源码，不包含 runtime、预编译 `rpu_backend.so`、
LightNav 上游源码和模型权重。

1. 按[统一安装指南](getting_started.zh.md)创建 Python 3.12 环境，并从当前 checkout
   编译安装 RhinoForge。不要复用其他提交生成的 `rpu_backend.so`。
2. 按[运行时资产说明](runtime_assets.zh.md#配置路径)配置正式 v1.2.0 runtime，设置
   `RHINO_LAUNCH_ROOT`、`RPU_KERNEL_LIB_PATH`、
   `RPU_KERNEL_LIB_PATH_EXPANSION` 和 `LD_LIBRARY_PATH`。runtime 必须与
   [`release/runtime-dependencies.json`](../release/runtime-dependencies.json)匹配。
3. 单独准备本文开头指定版本的 LightNav 源码和完整模型。不要在 LightNav 目录执行
   `pip install -e .`；运行脚本通过 `--lightnav-source` 加载源码。

模型目录必须包含权重、`eval_config.json`、processor/tokenizer 文件和
`action_tokenizer/`。

## W8A16 权重转换

先在原始未量化 CPU 模型（按 LightNav 上游加载口径为 BF16）上采集 Text 36 层、7 类
投影的输入激活二阶矩。当前校准使用客户
35 帧序列中的第 9、14、19、24、29、34 帧完整窗口，并按 FP16 的 5 个输出 token
执行 teacher forcing。这里的帧号从 0 开始。统计文件必须恰好包含 252 个 `float32`
向量。

先用原始 FP16 checkpoint 按[运行真实图片序列](#运行真实图片序列)生成推理结果，再采集统计：

```bash
python examples/lightnav_collect_activation_stats.py \
  --input /path/to/dataset.json \
  --images-dir /path/to/images \
  --teacher-output /path/to/fp16_result.json \
  --checkpoint /path/to/LightNav-0 \
  --lightnav-source /path/to/LightNav-0-source \
  --history-frames 9 \
  --frame-indices 9,14,19,24,29,34 \
  --output /outside/the/repository/lightnav_activation_moments.safetensors
```

`--teacher-output` 必须是同一图片序列的 FP16 推理结果，每个指定帧必须恰好有 5 个
token。统计文件是外部模型资产，仓库的 `*.safetensors` 规则会忽略它；不要强制加入 Git。

若输入是客户 PTQ 数据目录（每个子目录包含连续的 `image_*.jpg` 或 `image_*.png`，以及 `action.json`），
直接使用原模型记录的 5 个动作 token 采集全部 episode：

```bash
python examples/lightnav_collect_ptq_activation_stats.py \
  --input-root /path/to/hx_ptq_data \
  --checkpoint /path/to/LightNav-0 \
  --lightnav-source /path/to/LightNav-0-source \
  --output /outside/the/repository/lightnav_activation_moments.safetensors
```

脚本固定采用 9 帧历史加 1 帧当前画面的口径，每个 episode 选取中间帧作为一条校准
样本；若中间帧前不足 9 帧，则使用当时已有的全部历史。统计文件仍是外部模型资产，
不提交到 Git。

从原始 FP16 checkpoint 生成全 Text W8 + Vision W8 配置：

```bash
PYTHONPATH=python python -m rpu_backend.quant.convert_qwen3_vl \
  --bits 8 \
  --lightnav-activation-stats /path/to/lightnav_activation_moments.safetensors \
  --lightnav-vision-w8 \
  --src /path/to/LightNav-0 \
  --dst /path/to/LightNav-0-activation-vision-w8a16
```

转换器对 252 个 Text 投影执行激活感知逐输出通道 W8 量化；Vision Encoder 在安装时
执行逐输出通道 W8 量化。转换器会拒绝缺失、多余、形状错误或非有限的激活统计，也只
接受精确匹配的 LightNav-0 配置。校准统计作为模型资产单独交付，不在 Git 仓库内。

## 运行真实图片序列

输入 JSON 必须包含非空的 `prompt`（或 `instruction`）和按时间排序的 `images` 数组；
仅支持 `task="tracking"`。图片路径默认相对于 JSON，也可用 `--images-dir` 指定。

运行命令：

```bash
python examples/lightnav_inference.py \
  --input /path/to/dataset.json \
  --images-dir /path/to/images \
  --checkpoint /path/to/LightNav-0-activation-vision-w8a16 \
  --lightnav-source /path/to/LightNav-0-source \
  --history-frames 9 \
  --constrained-head \
  --output /path/to/inference_result.json
```

输出 JSON 按帧记录 5 个 token、输入 token 数、视觉缓存命中/缺失和各阶段耗时。
`total` 包含准备、Vision 和文本生成；`frame_total` 还包含 Graph 清理和请求外围处理，
两者都不包含模型加载和全部图片的初始解码/缩放。

`--constrained-head` 对应 LightNav 五位置动作语法，也是下表性能的测试条件。若应用使用
完整词表解码，必须单独验证输出和性能。

FP16 跟踪推理可加 `--decode-actions`。每帧保留 `token_ids`，并用同一 checkpoint 的
`action_tokenizer` 解码为 `waypoints`、`stop` 和 `visible`。每条轨迹为十个机器人局部坐标
`[前向米, 左向米, 偏航弧度]`。逐帧回放时，官方 EVT-Bench 客户端读取
`inferences[i].response`。整份离线报告应由调用方按帧索引读取。

闭环仿真使用 WebSocket，每次传入当前 RGB 画面和本步指令。FP16 服务需要 Python 环境
安装上游 LightNav-0 所需的 `websockets` 依赖。

```bash
python examples/lightnav_serve.py \
  --checkpoint /path/to/LightNav-0-FP16 \
  --lightnav-source /path/to/LightNav-0-source \
  --host 127.0.0.1 --port 8050
```

客户端按官方协议发送 `login`、每集开始时发送 `reset`、每步发送带 `seq` 的 `next`。
收到同一序号且含 `data.actions` 的成功响应后，再用仿真已有的控制映射执行轨迹。
服务最多保留当前帧与最近九帧，历史不足时使用已有帧。每个连接有独立历史与视觉缓存，
R1 推理逐请求串行执行。

W8A16 在线服务可加 `--reuse-episode-graphs`，用真实帧按需建图，并在同一模型进程内复用。
指令改变后，已缓存的兼容输入形状仍可命中。新形状首次出现时补建。每集 `reset` 会清空
该连接的历史和视觉缓存，KV 位置仍在每次推理前重置。文本图缓存接近容量上限时清理后再建。
这一路径启动时预留 36 个 Graph arena，32 个供文本图使用，其余供 Vision 和运行时使用。
R1 上的 W8A16 低延时配置在启动前设置 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`，
以限制主机侧的 PyTorch 并行线程数。

开场指令已知时，可同时传入 `--warmup-instruction '跟随穿红衣的人'`。服务在监听前
用独立的合成画面准备各历史长度的 Graph，并把预热耗时单独写入日志。可重复传入该选项
以覆盖多个指令。实际请求继续使用真实历史窗，未覆盖的输入形状首次使用时补建。
Text 和 Vision 均为 W8A16 时，可加 `--optimize-startup-vision`。在第 4、6、8 帧计算并缓存
下一帧会用到的视觉组，优先复用单视觉组 Graph。该选项会把一部分 Vision 工作移到前一帧。

FP16 精度对照时，可向单段推理、PTQ 评测或 WebSocket 服务添加 `--recompute-vision`。
每次请求把当前窗口的全部 tubelet 一次送入 Vision，避免跨请求的 Vision 合批方式改变
同一帧的中间特征。历史窗口和文本解码规则保持 9+1 串行口径。稳态缓存计数为
`0/5`，精度对照时应同时记录其推理延时。

需要保留历史视觉缓存时，FP16 可用 `--stable-vision-cache`。它缓存主视觉特征和
DeepStack 第一次线性投影的输出。每步只对缺失 tubelet 运行 ViT，然后按当前窗口的
帧序合并 DeepStack 激活，再做 GELU、第二次线性投影和池化。这样 GELU 使用当前整窗的
输入形状，历史 ViT 的稳态命中/缺失仍为 `4/1`。
缓存前后的 DeepStack 合并由 Qwen3-VL 的共享 eager FP16 路径实现。

与客户 BF16 输出对齐时，可用 `--stable-vision-cache --bf16-logits`。每步按 BF16 对分数
舍入后选取 token，Vision、Text 权重和 KV 缓存按 FP16 配置执行。测试 Text 累加精度时，
可单独使用 `--text-acc32` 在加载时启用 FP32 累加。单段推理、PTQ 评测和 WebSocket
服务支持这两个选项，离线报告记录 `bf16_logits` 和 `text_linear_acc32`。

## 客户 PTQ 数据离线评测

下面的命令对每个 episode 从第一帧开始运行真实滑窗，并逐帧比较 `action.json` 中原始
LightNav-0 的 5 个动作 token：

```bash
python examples/lightnav_ptq_evaluate.py \
  --input-root /path/to/hx_ptq_data \
  --checkpoint /path/to/LightNav-0-activation-vision-w8a16 \
  --lightnav-source /path/to/LightNav-0-source \
  --output /outside/the/repository/ptq_evaluation.json
```

报告同时给出逐位置 token 一致率、稳态视觉缓存命中/缺失分布，以及准备、Vision、
Prefill、Decode 5 token、整帧耗时的中位数、平均值和 P95。前 9 帧按已有历史逐步增长；稳定态从零基
`frame_index=10`（第 11 张图）开始，排除 `frame_index=9` 首次完整窗口的 Graph
构建。`accuracy.by_history_phase` 记录第 1–9 帧、第 10 帧及第 11 帧后的匹配数和样本数。
4 Hz 的离线性能门槛是稳定态平均整帧耗时不超过
250 ms。原模型闭环成功率为 91%，允许掉点 8 个百分点时，量化模型闭环成功率门槛为
83%；离线 token 一致率不能替代闭环仿真结果。

### Episode 启动 Graph 预热

单段推理和客户 PTQ 评测都支持 `--warmup-startup-graphs`。该参数在首帧计时前准备逐步增长的
历史窗口所需的 Vision、Prefill 和 Decode Graph。预热使用独立的合成画面和视觉缓存。实际推理仍取
每帧真实可用的历史，使用独立的视觉缓存，并按原有规则生成五个动作 token。

实时服务可在装载模型前调用 `examples/lightnav_inference.py` 中的
`reserve_episode_graph_arenas()`，为预热保留 16 个 Graph arena。确认指令、分辨率和历史窗口后，
调用 `prepare_episode_graphs()`，完成后再进入可以接收帧的状态。预热和实际请求使用同一 RPU 模型
及 KV 缓存，预热结束会重置 KV 位置。调用 `infer_episode()` 时传入 `prefill_graph_cache=None`，
保留已预热的 Graph。同一进程内准备 Graph 期间应暂停该模型的请求。离线评测在
`timing_ms.startup_frames` 给出第 1 至 10 帧的均值、
P95、最大耗时和超过 250 ms 的帧数。启用预热时，报告在 `startup_graph_warmup_ms` 单独列出
预热成本。进程启动、指令准备和在线帧率应分别测量。

使用交付版 W8A16 权重及第 5 个 token 的校准配置，在 R1 上用 12 个 episode（192 帧）复核。
基线前 10 帧平均 700.1 ms。预热并去掉单组视觉数据的冗余拼接后，两次独立进程测得
245.7 ms 和 246.7 ms，五个动作 token 均与基线逐帧一致。预热耗时约 4.6–5.3 秒。
复跑前 10 帧的 P95 为 298.5 ms，仍有单帧超过 250 ms。第 11 帧起平均约 253.7 ms。

## 性能

测试条件：

- 客户提供的 35 帧有序图片；
- 每次请求为 9 帧历史加 1 帧当前画面，共 347 个 prompt token；
- 视觉缓存稳态为 4/1，关闭 tubelet 预取和上一请求 token 候选；
- Text 252 个投影与 Vision Encoder 均为 W8A16，使用五位置语法 head；
- 取 `frame_index >= 10` 的 25 次稳态请求中位数；
- 模型加载、图片初始处理和滑窗填充不计入稳态结果。

| 运行 | 准备 | Vision | Prefill | Decode 5 | Total | 帧间总耗时 | 输出一致性 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 完整 FP16 | 17.736 ms | 75.981 ms | 139.914 ms | 210.631 ms | **444.629 ms** | **447.406 ms** | 参考 |
| 激活感知 Text W8 + Vision W8，冷启动 1 | 16.757 ms | 29.608 ms | 91.199 ms | 115.749 ms | **254.346 ms** | **255.810 ms** | 35/35 帧，175/175 token |
| 激活感知 Text W8 + Vision W8，冷启动 2 | 16.671 ms | 30.099 ms | 91.299 ms | 115.850 ms | **254.227 ms** | **256.213 ms** | 35/35 帧，175/175 token |

各阶段分别取中位数，因此阶段中位数之和可能与 `Total` 有小量差异。

完整汇总见
[`benchmark_results/lightnav_activation_w8_20261118/summary.json`](../benchmark_results/lightnav_activation_w8_20261118/summary.json)。

## 正确性与限制

运行脚本会比较缓存路径与重算路径的 pooler/DeepStack 特征，FP16 最大绝对误差容限为
`1e-3`。如果出现差异超限，不要放宽容限，应先检查 RhinoForge commit、
`rpu_backend.so`、runtime 算子资产和模型 checkpoint 是否匹配。

35 帧、175 token 一致只证明当前离线样本上的逐 token 一致性。校准和输出边界补偿均
来自这组数据，不能替代独立数据集和闭环导航成功率评测。

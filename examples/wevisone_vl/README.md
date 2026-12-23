# WeVisOne-VL 在 R1 上的推理与验证

2B 和 4B 共用[单图推理入口](#单图推理入口)，各自加载对应的像素 REF 扩展包。主干使用 Launch 1.2。

## 4B 人物抠图及 Qwen3-VL 回归（2026-12-23）

使用腾讯 WeVisOne-VL-4B 官方版本 `6b44a45873b4bbc7dca383922504430dc60eca23`，以 FP16 运行主干。输入 `seabreeze.jpg`（448×320），请求抠出人物。模型生成目标框和 `<OBJ>` 后，20×28 REF 生成透明度遮罩。连续四次的遮罩逐像素一致，按 0.5 二值化后前景均为 38,200 像素。腾讯官方 CPU FP32 实现在同一张图上生成相同目标框，端到端遮罩 IoU 为 99.93%，Alpha 平均绝对误差为 0.000250。

另用固定特征与 CPU FP32 像素解码器比较，20×28 和 28×28 两档的遮罩 IoU 分别为 99.76% 和 99.39%。

普通 Qwen3-VL-2B-Instruct 在同一块 R1 上对比基线 `5fafbc8` 与分支 `3d5c5bd`。对 `livingroom.jpg` 提问 `Describe this image.`，FP16 和 W8A16 各运行四次。两种精度的前四个 token 均与各自基线一致（1986、374、264、1632），图缓存保持两项，累计重放次数依次为 2、6、10、14。

## 2B 正式模型端到端性能（R1 八核，2026-12-18）

使用[腾讯 WeVisOne-VL-2B 官方权重](https://huggingface.co/tencent/WeVisOne-VL-2B/tree/fcf8c8ca7fa481b514005ef591c8b72bed39618a)，已校验主干和像素解码器 SHA-256。以 RhinoForge `10e2196` 的配置测试。视觉及激活保持 FP16，量化在加载时进行。开启视觉融合、图重放和贪心选词，重复惩罚 1.05。每步把模型选出的 token 送入下一步，全部请求都生成结束符。使用模型生成的框和 OBJ 特征抠图。

**这两张样例上，INT8 主干与 INT8 输出头兼顾速度与输出一致性。** 与 FP16 相比，客厅检测从 1.73 秒缩短至 1.07 秒，保留 7 个框。INT4 进一步缩短到 0.78 秒，但抱枕框从 4 个变成 3 个，少生成 5 个 token。比较相同工作量时请参考下文固定序列回放。

| 场景 | 主干 / 输出头 | 框数 | 输出 token | TTFT | TPOT | 文本结束后至框或 REF 输入就绪 | 像素 REF 含缩放 | 端到端 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 客厅检测 | FP16 / FP16 | 7 | 61 | 115.2 | 26.91 | 0.3 | — | 1729.1 |
| 客厅检测 | INT8 / FP16 | 7 | 61 | 103.9 | 18.19 | 0.3 | — | 1195.6 |
| 客厅检测 | INT8 / INT8 | 7 | 61 | 103.1 | 16.10 | 0.3 | — | 1069.3 |
| 客厅检测 | INT4 / INT8 | 6 | 56 | 100.6 | 12.33 | 0.3 | — | 779.3 |
| 人物抠图 | FP16 / FP16 | 1 | 11 | 122.8 | 26.52 | 115.7 | 344.9 | ≈848.1 |
| 人物抠图 | INT8 / FP16 | 1 | 11 | 111.7 | 17.85 | 102.8 | 340.7 | ≈733.6 |
| 人物抠图 | INT8 / INT8 | 1 | 11 | 109.6 | 15.74 | 103.1 | 338.9 | ≈707.5 |
| 人物抠图 | INT4 / INT8 | 1 | 11 | 108.0 | 11.95 | 102.0 | 340.7 | ≈669.1 |

**计时单位为毫秒。** 每档每场景预热一次，随后三次分别计时，各列独立取中位数。TTFT 从读图到首个 token 选出，含图像处理、提示编码、视觉前向和文本预填充。TPOT 为首个到最后一个 token 的时间差除以后续步数，包含选词。输出长度包含结束符。排除模型加载、首次建图、网络和结果写盘。

- 客厅检测使用 `livingroom.jpg`，448×448，输入 237 个 token。端到端直接计时到检测框解析完成。两档 INT8 的输出文本相同，和 FP16 相比框坐标最大偏差为归一化坐标的 2/1000。
- 人物抠图使用 `seabreeze.jpg`，448×320，输入 179 个 token。文本结束后还需重新编码、第二次图文前向、特征读回及整理。新版 20×28 REF 在独立进程接收本档最后一次请求的特征，输出原生 Alpha，再由 CPU 恢复到 448×320。**≈ 表示分段实测相加**，取读图至 REF 输入就绪的中位数加像素阶段中位数，不含进程间交接和 REF 初始化。
- 以 FP16 主干配相同 REF 的掩码为对照，Alpha 阈值 0.5 时，INT8 / FP16、INT8 / INT8、INT4 / INT8 的掩码 IoU 分别为 99.85%、99.83%、99.01%。每种配置的四次生成文本均一致。这里衡量的是单张图片上的输出差异，未使用人工标注，也未评估整套数据集精度。
- 独立 REF 进程退出时仍报告一个未释放的 `bufModule`，尚未验证长期运行的资源占用。

## 按视觉特征网格选择像素解码 REF

单目标抠图按四层合并前 ViT 特征的实际高度和宽度选档。RGB 固定为 1024×1024，REF 在 RPU 上完成像素解码和 Sigmoid，返回 `[1,1,1024,1024]` 的 Alpha。CPU 使用双线性插值恢复目标尺寸，`align_corners=False`。只改变输出尺寸时无需重新编译。网格变化时须有对应的 REF，程序不会自动拉伸特征或退回 CPU。

### 构建两档

在本目录运行。导出环境需包含上游 WeVisOne、PyTorch、ONNX 和 ONNX Runtime。编译使用 Rhino MLIR SDK 的 Python。网格参数和目录名均为高×宽。

```bash
set -e
for h in 20 28; do
    grid=${h}x28
    d=work/$grid
    python export_pixel.py "$CHECKPOINT/mask_decoder.pt" "$IMAGE" "$d" --grid "$h" 28
    python - "$d" <<'PYTHON'
import pathlib, sys
import onnxruntime as ort
directory = pathlib.Path(sys.argv[1])
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
options.optimized_model_filepath = str(directory / "basic.onnx")
ort.InferenceSession(str(directory / "pixel-decoder.onnx"), options, providers=["CPUExecutionProvider"])
PYTHON
    python prepare_ref_onnx.py "$d/basic.onnx" "$d/pool.onnx" --pool-group-norm
    python rewrite_box_position.py "$d/pool.onnx" "$d/final.onnx"
    "$MLIR_PYTHON" compile_ref.py "$d/final.onnx" "$d/inputs-0.npz" "refs/$grid"
done
```

每档保留 `compile.json`、`model.json` 和 `model.ref`。旧版内置输出缩放的 REF 不能直接用于此入口。新增网格需要单独编译和验证。

### 推理

在 RhinoForge 环境运行第一条命令。示例图的 `--matting-size` 按宽、高传入，448×320 对应 20×28，448×448 对应 28×28。加上 `--export-pixel-inputs` 后跳过 CPU 像素解码，保存固定框的输入。有单个生成框时另存 `generated-pixel.npz`。特征文件只用于本地验证。

```bash
python verify_wevisone_r1.py "$CHECKPOINT" "$UPSTREAM" trial --device rpu --matting-size 448 320 --export-pixel-inputs
```

在具备 py_rrt_engine 和 PyTorch 的 R1 环境运行以下命令。`--output-hw` 按高、宽传入。输出为 NCHW 格式的 FP32 数组。请按原图比例选档，若预处理含补边或裁剪，需要对应的逆变换。

```bash
python pixel_ref.py refs trial/forced-pixel.npz alpha.npy --output-hw 640 896
```

常驻进程可创建一个 `PixelRefs(root)`，串行调用 `decode(inputs, (height, width))`，最后在 `finally` 中调用 `close()`。首次使用某档时加载一次，后续按网格复用。独立命令每次启动会重新加载。

### R1 分档复测

| 特征网格（高×宽） | 输出（宽×高） | 像素阶段中位数 | 最低掩码 IoU |
|---|---|---:|---:|
| 20×28 | 448×320 | 345.9 ms | 98.75% |
| 28×28 | 448×448 | 340.9 ms | 98.68% |
| 20×28 | 896×640 | 344.2 ms | 98.77% |
| 28×28 | 1280×720 | 352.2 ms | 98.80% |

2026 年 12 月 18 日在同一进程按表中顺序切换网格。每行交替运行两组样本共 4 次，耗时取后 3 次中位数，包括输入检查、REF 执行、Alpha 读回和 CPU 缩放，不含磁盘读写。使用真实像素解码器权重和合成视觉、目标特征，与 CPU FP32 输出按 0.5 阈值比较。跨比例尺寸仅验证缩放行为。旧版固定尺寸 REF 的端到端估算见下节，不能直接当作分档版耗时。

## 热态请求耗时（毫秒，旧版固定尺寸 REF）

2026 年 12 月 18 日在 R1 八核上复测。每种配置、每个场景预热 1 次，再测 3 次，表中各列独立取中位数。检测的端到端耗时为固定序列回放实测，抠图的端到端耗时为分段估算，以 ≈ 标注。

| 场景 | 主干 / 输出头 | TTFT | TPOT | 文本输出后处理（不含 REF） | 像素 REF | 端到端 |
|---|---|---:|---:|---:|---:|---:|
| 客厅检测 | FP16 / FP16 | 112.3 | 26.39 | 0.3 | — | 1696.2 |
| 客厅检测 | INT8 / FP16 | 102.9 | 17.68 | 0.3 | — | 1164.3 |
| 客厅检测 | INT8 / INT8 | 99.7 | 15.57 | 0.3 | — | 1034.8 |
| 客厅检测 | INT4 / INT8 | 97.7 | 11.80 | 0.3 | — | 807.2 |
| 人物抠图 | FP16 / FP16 | 119.5 | 26.36 | 114.3 | 333.5 | ≈830.9 |
| 人物抠图 | INT8 / FP16 | 112.2 | 17.61 | 103.3 | 334.6 | ≈725.4 |
| 人物抠图 | INT8 / INT8 | 108.2 | 15.54 | 100.3 | 334.4 | ≈699.5 |
| 人物抠图 | INT4 / INT8 | 106.2 | 11.86 | 99.8 | 333.1 | ≈659.2 |

- **TTFT** 从读图开始，到首次选出 token 为止，包含缩放、提示词编码、视觉前向、文本预填充和首次选词。
- **TPOT** 为同一请求从首个 token 到最后一个 token 的用时除以后续步数，包含逐步前向和选词。下方单步基准只计模型前向。
- **客厅检测** 按 61 个输出 token 计，首个 token 后还有 60 步。端到端计时到文本转换和 7 个框解析完成。
- **人物抠图** 按 11 个输出 token 计，首个 token 后还有 10 步。主干计时到文本转换、第二次图文编码与前向、特征读回和 REF 输入整理完成。使用各配置最后一次请求的特征，在独立进程测量像素 REF 执行和 448×320 透明度掩码读回。端到端估算为主干请求中位数加 REF 中位数，未计跨进程传输和调度。
- 各次请求可按 TTFT + 后续步数 × TPOT + 文本输出后处理 + 像素 REF 分解。各列中位数相加可能与总耗时有小幅差异。均不计模型加载、REF 初始化、网络和结果写盘。

**适用范围**　本轮用种子 17 的合成权重和两张示例图，每步执行选词，下一步固定喂入历史 FP16 答案中的 token，后处理也使用该答案。这样能对齐四种精度的工作量。数据仅用于比较固定输出长度的延迟，正式权重数据见文首。

四组 REF 输出均为有限值。独立 REF 进程退出时运行库报告一个未释放的 bufModule，长时间运行下的资源占用尚未验证。

## 不同权重精度的单步耗时

R1 八核，单张图片，使用相同种子 17 生成的同尺寸合成权重。每个场景固定依次输入 token 200 至 209，预热 2 步，取随后 8 步模型前向耗时的中位数。表中参数用于 [verify_wevisone_r1.py](verify_wevisone_r1.py) 的 `--device rpu` 路径，仅用于选择精度。

| 文本主干 | 输出头 | 精度参数 | 客厅检测（448×448，237 个输入 token） | 人物抠图（448×320，179 个输入 token） |
|---|---|---|---:|---:|
| FP16 | FP16 | 默认 | 26.56 ms | 26.22 ms |
| INT8 | FP16 | `--text-w8` | 17.51 ms | 17.54 ms |
| INT8 | INT8 | `--text-w8 --head-w8` | 15.50 ms | 15.46 ms |
| INT4 | INT8 | `--text-w4` | 11.78 ms | 11.70 ms |

视觉编码器、词嵌入和激活保留 FP16。INT8 按输出通道量化，INT4 主干每 32 个权重共享一个 FP16 缩放系数。`--text-w4` 自动启用 INT8 输出头。输出头补齐到 152,704 行，生成时只使用前 152,680 列。

## 按场景步数复测

以下两组均使用 INT8 输出头和同一版运行库。客厅检测固定输入 token 200 至 259，人物抠图固定输入 200 至 209。单步中位数剔除前两步，累计耗时包含全部步骤。计时仅覆盖逐 token 模型前向，不含加载、视觉编码、预填充、选词或像素解码。

| 场景 | INT8 主干单步 | INT4 主干单步 | INT8 主干累计 | INT4 主干累计 | 累计耗时降幅 |
|---|---:|---:|---:|---:|---:|
| 客厅检测 60 步 | 15.58 ms | 11.81 ms | 945.1 ms | 722.7 ms | 23.5% |
| 人物抠图 10 步 | 15.44 ms | 11.64 ms | 155.1 ms | 117.0 ms | 24.6% |

两种精度预热后均正常重放计算图。两者首选 token 在客厅检测中有 52/60 步一致，人物抠图中有 10/10 步一致。抠图各步始终选中同一个 token。固定输入不会将预测差异传递到下一步，正式权重结果见文首。

### 单图推理入口

将对应型号的像素扩展包解压到本地目录。在 RhinoForge 环境中安装上游
WeVisOne Python 模块（提交 `80ecbdddb9526727c312f2c837d97e0ddf04e01f`）。
像素任务还需要与本机 Python 和 R1 匹配的 `py_rrt_engine`。主干使用 Launch 1.2。
输入为 RGB 单图，像素任务当前限单个目标，视觉网格为 20×28 或 28×28。

```python
from PIL import Image
from wevisone_vl.prompts import build_prompt
from rpu_backend.adapters.wevisone_vl.model import WeVisOneVL

image = Image.open("person.jpg").convert("RGB").resize((448, 320))
runner = WeVisOneVL(checkpoint, refs=unpacked_ref_directory)
try:
    result = runner.predict(image, build_prompt("matting", "person", image_size=image.size), pixels=True)
    print(result["response"])
    alpha = result["alpha"]  # [1,1,H,W]，未生成目标框时为 None
finally:
    runner.close()
```

`python package_refs.py refs "$CHECKPOINT/mask_decoder.pt" extension.tar.gz`
生成独立像素包。加上 `--engine-dir "$ENGINE_DIR"` 可同时打入 aarch64 CPython 3.12 的 REF 引擎。2B 与 4B 使用各自的官方像素权重和两档编译产物。

交付包中的 `engine/` 适用于 Linux aarch64 和 CPython 3.12。启动前将该目录加入 `PYTHONPATH` 和 `LD_LIBRARY_PATH`，并确保它所在的文件系统允许加载动态库。

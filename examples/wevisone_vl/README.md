# WeVisOne-VL 在 R1 上的推理与验证

2B 和 4B 共用[单图推理入口](#单图推理入口)，共用一个 R1 像素 REF 扩展包。主干使用 Launch 1.2。

## 图片分辨率限制

**2B 和 4B 的默认像素扩展包支持 448×320 和 448×448 两档视觉输入。** 图片尺寸按宽×高写，特征网格按高×宽写。选档依据是处理器输出的 `image_grid_thw`，原图文件的尺寸和最终 Alpha 尺寸都不参与选档。

| 预处理后的图片（宽×高） | `image_grid_thw`（帧、高、宽） | Patch 数 | 默认抠图支持情况 |
|---|---|---:|---|
| 448×320 | `[1,20,28]` | 560 | 支持，使用 `20x28` |
| 448×448 | `[1,28,28]` | 784 | 支持，使用 `28x28` |
| 320×448 | `[1,28,20]` | 560 | 缺少竖图档，不能复用 `20x28` |
| 640×480 | `[1,30,40]` | 1,200 | 超出主干入口限制，也没有对应 REF |

- **原图**可以来自其他分辨率。优先在调用前等比缩放至已有档位，比例不一致时可补边。保存缩放和补边参数，输出后先去掉补边，再把掩码、框坐标映射回原图。当前入口不会自动选最近档或撤销补边。直接拉伸可能改变目标形状。
- **主干**使用 16×16 Patch，合并前网格为 `(处理后高度 / 16, 处理后宽度 / 16)`。2×2 合并要求网格两边都是正偶数，建议输入两边均对齐到 32 像素。以实际 `inputs.image_grid_thw.tolist()` 为准。[单图编码入口](../../python/rpu_backend/adapters/wevisone_vl/pipeline.py)每次最多接收 784 个 Patch、512 个图文 token，抠图第二次编码也受此限制。2B FP16 默认开启视觉融合，检测和抠图都限表中前两档网格。纯检测无需像素 REF，若需尝试主干范围内的其他网格，加载时传入 `optimized=False`。关闭融合不会增加像素 REF 档位。
- **像素解码**当前限单图单目标。四层视觉特征必须匹配同一网格。缺档时会报错，不自动切换到 CPU。内部 RGB 和原生 Alpha 固定为 1024×1024。
- **只改变输出尺寸无需重新编译。** 例如同一份 448×320 输入可用 `20x28` 档恢复出 896×640 Alpha。独立脚本使用 `--output-hw 640 896`（高、宽），`WeVisOneVL.predict` 默认返回传入图片的尺寸。放大输出不会增加视觉输入的细节。

### 如何新增输入分辨率

以下用 **320×448 竖图**说明扩展步骤。该档尚未随包交付或完成板端验证。建议先保留默认两档进行对照。

1. **确认主干支持。** 用 `--matting-size 320 448`（宽、高）检查首次和第二次编码，预期网格为 `[1,28,20]`。若启用视觉融合，在 [vision.py](../../python/rpu_backend/adapters/qwen3_vl/vision.py) 的 `wevisone_fused` 网格检查中增加 `[[1, 28, 20]]` 并同步更新报错。先在开发分支验证视觉前向、特征读回和图重放，再发布新档。对于 640×480 等超过 784 个 Patch 的输入，还需评估视觉网格上限、图文序列长度、KV 缓存与设备内存，单改 REF 无法解决。
2. **按型号编译。** 在[构建流程](#分别构建两个型号并合并打包)中将 `for grid in 20x28 28x28; do` 改为 `for grid in 20x28 28x28 28x20; do`。若已有前两档产物，可只循环 `28x20`。导出参数为 `--grid 28 20`，2B 和 4B 分别生成 `refs/2B/28x20/`、`refs/4B/28x20/`，两者的 OBJ 宽度不同，不能互换。
3. **收录并打包。** [package_refs.py](package_refs.py) 的 `collect()` 按固定列表收集文件。把列表改为 `("20x28", "28x28", "28x20")`，再用下方合并命令输出到新文件并重新生成 SHA-256。用 `tar -tzf` 检查两个型号的新增目录都包含 `model.ref`、`model.json` 和 `compile.json`。单独添加编译目录不会自动进入发布包。
4. **在 R1 验证。** 在 REF 环境用 `python benchmark_ref.py refs/2B/28x20 work/2B/28x20` 对比 CPU 参考，4B 同样执行。再用新包按下方推理流程传入 `--matting-size 320 448`，独立输出传入 `--output-hw 448 320`。检查 Alpha 为 `[1,1,448,320]`、数值有限、方向正确。记录掩码 IoU、Alpha 误差和热态耗时，切回两档旧网格验证结果和重放。通过后再更新支持表。

## 4B 正式模型人物抠图

使用腾讯 WeVisOne-VL-4B 官方版本 `6b44a45873b4bbc7dca383922504430dc60eca23`，以 FP16 运行主干。输入 `seabreeze.jpg`（448×320），请求抠出人物。模型生成目标框和 `<OBJ>` 后，20×28 REF 生成透明度遮罩。连续四次的遮罩逐像素一致，按 0.5 二值化后前景均为 38,200 像素。腾讯官方 CPU FP32 实现在同一张图上生成相同目标框，端到端遮罩 IoU 为 99.93%，Alpha 平均绝对误差为 0.000250。

## 2B 正式模型端到端性能（R1 八核）

### FP16 单图入口

在 R1 八核、SDK 08L、Launch 1.2.0、PyTorch 2.10.0 和 Transformers 5.3.0 上，使用合并扩展包和官方 2B 权重。按下方示例创建一次 `WeVisOneVL`，每个场景预热 2 次，再调用 5 次，每列取中位数，单位为毫秒。

| 场景 | 输入（宽×高） | 输出 token | TTFT | TPOT | REF 含缩放 | predict 总耗时 |
|---|---|---:|---:|---:|---:|---:|
| 客厅检测 | 448×448 | 61 | 100.0 | 27.31 | — | 1738.9 |
| 人物抠图 | 448×320 | 11 | 94.1 | 26.67 | 338.2 | 810.2 |

计时从传入已缩放的 RGB 图片和提示词开始，到 `predict` 返回文本或 Alpha 为止，不含模型加载、读图、外部缩放和写盘。TTFT 计至首个 token 选出，TPOT 包含后续选词和结束符。抠图总耗时包含第二次图文前向、特征整理、REF 和 Alpha 尺寸恢复，直接在同一进程计时。

两张样例分别有 40/61 和 10/11 步直接采用映射选词结果。与关闭优化相比，检测仍返回 7 个框，仅沙发左边界变化 1/1000。人物框一致，Alpha 按 0.5 二值化后的掩码 IoU 为 99.96%。这是两条执行路径的一致性对比，未使用人工标注。

### 不同精度对比（含读图，抠图分段计时）

使用[腾讯 WeVisOne-VL-2B 官方权重](https://huggingface.co/tencent/WeVisOne-VL-2B/tree/fcf8c8ca7fa481b514005ef591c8b72bed39618a)，已校验主干和像素解码器 SHA-256。以 RhinoForge `10e2196` 的配置测试。视觉及激活保持 FP16，量化在加载时进行。开启视觉融合、图重放和贪心选词，重复惩罚 1.05。每步把模型选出的 token 送入下一步，全部请求都生成结束符。使用模型生成的框和 OBJ 特征抠图。

**这两张样例上，INT8 主干与 INT8 输出头兼顾速度与输出一致性。** 与 FP16 相比，客厅检测从 1.73 秒缩短至 1.07 秒，保留 7 个框。INT4 进一步缩短到 0.78 秒，但抱枕框从 4 个变成 3 个，少生成 5 个 token。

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
- 人物抠图使用 `seabreeze.jpg`，448×320，输入 179 个 token。文本结束后还需重新编码、第二次图文前向、特征读回及整理。20×28 REF 在独立进程接收本档最后一次请求的特征，输出原生 Alpha，再由 CPU 恢复到 448×320。**≈ 表示分段实测相加**，取读图至 REF 输入就绪的中位数加像素阶段中位数，不含进程间交接和 REF 初始化。
- 以 FP16 主干配相同 REF 的掩码为对照，Alpha 阈值 0.5 时，INT8 / FP16、INT8 / INT8、INT4 / INT8 的掩码 IoU 分别为 99.85%、99.83%、99.01%。每种配置的四次生成文本均一致。这里衡量的是单张图片上的输出差异，未使用人工标注，也未评估整套数据集精度。
- 使用 REF 的进程退出时仍报告一个未释放的 `bufModule`，尚未验证长期运行的资源占用。

## 安装 2B 和 4B 合并扩展包

在 Linux aarch64、CPython 3.12、Launch 1.2 的 R1 上使用。先安装包含合并包支持的 RhinoForge 和上游 WeVisOne Python 模块。扩展包只提供像素 REF 和共享运行库，主干、分词器和官方 `mask_decoder.pt` 仍由各自的模型目录提供。

```bash
sha256sum -c WeVisOne-VL-r1-extension.tar.gz.sha256
tar -xzf WeVisOne-VL-r1-extension.tar.gz
export REFS="$PWD/WeVisOne-VL-r1-extension"
export PYTHONPATH="$REFS/engine${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REFS/engine${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

```text
WeVisOne-VL-r1-extension/
├── manifest.json     # 两个模型的版本、像素权重摘要和共享引擎摘要
├── engine/           # py_rrt_engine 和 librhinort.so 各一份
├── 2B/               # OBJ 宽度 2048
│   ├── 20x28/
│   └── 28x28/
└── 4B/               # OBJ 宽度 2560
    ├── 20x28/
    └── 28x28/
```

两个型号都传入同一个根目录 `$REFS`，不要传入子目录。主干入口按模型配置选择型号，独立像素脚本按 OBJ 宽度选择型号。随后根据实际视觉网格选择 REF。加载前核对模型身份、输入规格和 REF 校验值。旧版单型号扩展包仍可使用原来的根目录。

## 按视觉特征网格选择像素解码 REF

单目标抠图按四层合并前 ViT 特征的实际高度和宽度选档。RGB 固定为 1024×1024，REF 在 RPU 上完成像素解码和 Sigmoid，返回 `[1,1,1024,1024]` 的 Alpha。CPU 使用双线性插值恢复目标尺寸，`align_corners=False`。只改变输出尺寸时无需重新编译。网格变化时须有对应的 REF，程序不会自动拉伸特征或退回 CPU。

### 分别构建两个型号并合并打包

在本目录运行。设置 `CHECKPOINTS` 为两个模型目录的父目录，`IMAGE` 为样例图，`ENGINE_DIR` 为共享运行库所在目录，`MLIR_PYTHON` 为编译环境解释器。导出环境需包含上游 WeVisOne、PyTorch、ONNX 和 ONNX Runtime。编译使用 Rhino MLIR SDK 的 Python。网格参数和目录名均为高×宽。

```bash
set -e
for model in 2B 4B; do
    checkpoint="$CHECKPOINTS/WeVisOne-VL-$model"
    for grid in 20x28 28x28; do
        h=${grid%x*}
        w=${grid#*x}
        d=work/$model/$grid
        python export_pixel.py "$checkpoint/mask_decoder.pt" "$IMAGE" "$d" --grid "$h" "$w"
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
        "$MLIR_PYTHON" compile_ref.py "$d/final.onnx" "$d/inputs-0.npz" "refs/$model/$grid"
    done
done
python package_refs.py refs/2B "$CHECKPOINTS/WeVisOne-VL-2B/mask_decoder.pt" \
    WeVisOne-VL-r1-extension.tar.gz \
    --also refs/4B "$CHECKPOINTS/WeVisOne-VL-4B/mask_decoder.pt" \
    --engine-dir "$ENGINE_DIR"
sha256sum WeVisOne-VL-r1-extension.tar.gz > WeVisOne-VL-r1-extension.tar.gz.sha256
```

如果已有两份旧包，先分别解压，用两个解压目录替换命令中的 `refs/2B` 和 `refs/4B`，选择其中一份兼容的 `engine/` 作为 `ENGINE_DIR`，直接执行打包和校验命令即可。省略 `--also` 可生成旧版单型号包。

每档保留 `compile.json`、`model.json` 和 `model.ref`。旧版内置输出缩放的 REF 不能直接用于此入口。新增网格需要单独编译和验证。

### 推理

2B 的[验证脚本](verify_wevisone_r1.py) 在 `--device rpu` 下默认使用 FP16，自动开启与单图入口相同的优化。输出摘要中应有 `"optimized": true`。可用 `--no-optimized` 关闭两项优化做对照。量化配置需显式加 `--optimized` 才会开启这两项优化。

仅量化文本主干用 `--text-w8`，同时量化输出头用 `--text-w8 --head-w8`，INT4 主干搭配 INT8 输出头用 `--text-w4`。视觉编码器、词嵌入和激活保留 FP16。输出头补齐至 152,704 行，生成只使用前 152,680 列。

在 RhinoForge 环境将 `CHECKPOINT` 设置为要使用的模型目录。示例图的 `--matting-size` 按宽、高传入，448×320 对应 20×28，448×448 对应 28×28。加上 `--export-pixel-inputs` 后跳过 CPU 像素解码，保存固定框的输入。有单个生成框时另存 `generated-pixel.npz`。特征文件只用于本地验证。

```bash
python verify_wevisone_r1.py "$CHECKPOINT" "$UPSTREAM" trial --device rpu --matting-size 448 320 --export-pixel-inputs
```

在具备 py_rrt_engine 和 PyTorch 的 R1 环境运行以下命令。`--output-hw` 按高、宽传入。输出为 NCHW 格式的 FP32 数组。请按原图比例选档，若预处理含补边或裁剪，需要对应的逆变换。

```bash
python pixel_ref.py "$REFS" trial/forced-pixel.npz alpha.npy --output-hw 640 896
```

常驻进程可按型号创建 `PixelRefs(root, hidden_size=2048)` 或 `PixelRefs(root, hidden_size=2560)`，串行调用 `decode(inputs, (height, width))`，最后在 `finally` 中调用 `close()`。首次使用某档时加载一次，后续按网格复用。独立命令每次启动会重新加载。

### 单图推理入口

按上文安装合并扩展包并将环境变量 `CHECKPOINT` 指向 2B 或 4B 模型目录。在 RhinoForge 环境中安装上游
WeVisOne Python 模块（提交 `80ecbdddb9526727c312f2c837d97e0ddf04e01f`）。
像素任务还需要与本机 Python 和 R1 匹配的 `py_rrt_engine`。主干使用 Launch 1.2。
输入为 RGB 单图，像素任务当前限单个目标，视觉网格为 20×28 或 28×28。

**2B 无需额外参数。** `WeVisOneVL` 在加载时将视觉特征合并放入 RPU 执行图，生成时通过 DMA-BUF 映射选词。若候选 token 已出现，仍在 CPU 上计算重复惩罚。返回的 `mapped_pick_steps` 统计直接采用映射结果的次数。4B 的默认配置保持不变。

对照测试时，先关闭当前实例，再用 `WeVisOneVL(checkpoint, refs=refs, optimized=False)` 加载。连续请求应复用同一实例，让执行图和各档 REF 在预热后复用。

```python
import os
from PIL import Image
from wevisone_vl.prompts import build_prompt
from rpu_backend.adapters.wevisone_vl.model import WeVisOneVL

image = Image.open("person.jpg").convert("RGB").resize((448, 320))
runner = WeVisOneVL(os.environ["CHECKPOINT"], refs=os.environ["REFS"])
try:
    prompt = build_prompt("matting", "person", image_size=image.size)
    result = runner.predict(image, prompt, pixels=True)
    print(result["response"], result["mapped_pick_steps"])
    alpha = result["alpha"]  # [1,1,H,W]，未生成目标框时为 None
finally:
    runner.close()
```

复测上表时，抠图使用 `seabreeze.jpg`。检测将图片换成 `livingroom.jpg`，缩放至 448×448，使用 `build_prompt("detection", ["sofa", "pillow", "coffee table", "lamp"])`，调用 `runner.predict(image, prompt)`。只计时 `predict` 调用，验证脚本的特征导出耗时不等于单图推理耗时。

运行前请确保 `engine/` 所在的文件系统允许加载动态库。

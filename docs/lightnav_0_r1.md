# LightNav-0 R1 Run Guide

[简体中文](lightnav_0_r1.zh.md) | English

This port targets the public `LightOriginsHQ/LightNav-0` model and pins:

- RhinoForge branch: `feat/lightnav-0-r1-cache`
- LightNav-0 revision: `826dc5fbfa37afa8293d2e336d329b6ffc0bfb64`
- Upstream LightNav source commit: `3015508b70fb6e30bbd66701e94c9b916dcb8df8`
- R1 runtime: v1.2.0

Each request produces five tokens: two pointing tokens and three RVQ action
tokens.

## Delivery configuration

| Item | Configuration |
|---|---|
| Input window | Up to nine history frames plus one current frame |
| Vision cache | Two frames per tubelet; steady full-window result is 4 hits and 1 miss |
| Prefetch | `prefetch_latest=False` to avoid recomputing a duplicate tubelet |
| Text precision | W8A16 for all 252 Attention/MLP projections in 36 layers |
| Vision precision | W8A16 Vision Encoder; FP16 pooler and DeepStack post-processing |
| Retained at FP16 | Action output head, embedding, and norms |
| Output head | Five-position action grammar, physically padded to 1,408 rows per position |
| Decode | Standard autoregressive generation of five tokens |
| Previous-request token draft | Disabled |
| Graphs | Safely rebound Prefill and Decode Graphs reused after the full window is established |

The Vision cache stores the pooler output and three DeepStack features for each
tubelet. Historical hits are reused, and only the current missing tubelet runs
the ViT. Vision embeddings and M-RoPE change with every request, so the text
path still executes a complete Prefill. Graph reuse only reduces capture and
kernel-dispatch overhead; it does not reuse text results from the previous
request.

Text W8 uses input-activation second moments, and Vision W8 uses an encoder
range scale of 1.04. The five-position grammar head has no fixed token bias and
still returns the standard five action tokens.

## Environment

The GitHub branch contains RhinoForge source only. It does not include the
runtime, a prebuilt `rpu_backend.so`, upstream LightNav source, or model weights.

1. Follow the [unified installation guide](getting_started.md) to create a
   Python 3.12 environment and build RhinoForge from the current checkout. Do
   not reuse an `rpu_backend.so` built from another commit.
2. Follow [runtime assets](runtime_assets.md#configure-paths) to configure the
   official v1.2.0 runtime and set `RHINO_LAUNCH_ROOT`,
   `RPU_KERNEL_LIB_PATH`, `RPU_KERNEL_LIB_PATH_EXPANSION`, and
   `LD_LIBRARY_PATH`. The runtime must match
   [`release/runtime-dependencies.json`](../release/runtime-dependencies.json).
3. Obtain the upstream LightNav source and complete checkpoint revisions pinned
   above. Do not run `pip install -e .` in the LightNav checkout; the runner
   loads it through `--lightnav-source`.

The model directory must contain the weights, `eval_config.json`,
processor/tokenizer files, and `action_tokenizer/`.

## W8A16 conversion

Collect input-activation second moments for all seven projection types in all
36 Text layers on the original unquantized CPU model (BF16, matching the
upstream LightNav loader). The current calibration uses full windows at frames
9, 14, 19, 24, 29, and 34 of the customer sequence, with all five FP16 output
tokens teacher-forced. Frame indices are zero-based. The statistics file must
contain exactly 252 float32 vectors.

First produce the FP16 result with the original checkpoint as described in
[Run an ordered image sequence](#run-an-ordered-image-sequence), then collect
the statistics:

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

`--teacher-output` must be the FP16 inference result for the same image sequence,
with exactly five tokens for every selected frame. The statistics file is an
external model asset covered by the repository's `*.safetensors` ignore rule;
do not force-add it to Git.

For the customer PTQ directory (each child contains contiguous `image_*.jpg`
or `image_*.png` files and `action.json`), collect all episodes directly from the five original
model action tokens:

```bash
python examples/lightnav_collect_ptq_activation_stats.py \
  --input-root /path/to/hx_ptq_data \
  --checkpoint /path/to/LightNav-0 \
  --lightnav-source /path/to/LightNav-0-source \
  --output /outside/the/repository/lightnav_activation_moments.safetensors
```

The script fixes the input contract at nine history frames plus the current
frame and selects the middle frame of each episode as one calibration sample.
If fewer than nine prior frames exist, it uses all available history. The
statistics remain an external model asset and must not be committed to Git.

Create the full Text-W8 + Vision-W8 checkpoint from the original FP16 checkpoint:

```bash
PYTHONPATH=python python -m rpu_backend.quant.convert_qwen3_vl \
  --bits 8 \
  --lightnav-activation-stats /path/to/lightnav_activation_moments.safetensors \
  --lightnav-vision-w8 \
  --src /path/to/LightNav-0 \
  --dst /path/to/LightNav-0-activation-vision-w8a16
```

The converter applies activation-aware per-output-channel W8 to all 252 Text
projections. The Vision Encoder is quantized per output channel during install.
It rejects missing, extra, malformed, or non-finite activation statistics and
accepts only the exact LightNav-0 geometry. The calibration artifact is a model
asset delivered separately from this Git repository.

## Run an ordered image sequence

The input JSON must contain a nonempty `prompt` (or `instruction`) and an
ordered `images` array. Only `task="tracking"` is supported. Image paths are
relative to the JSON by default or to `--images-dir` when provided.

Run the ordered sequence:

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

The output JSON records five tokens, input-token count, Vision cache hits and
misses, and stage timings for every frame. `total` includes preparation, Vision,
and text generation. `frame_total` also includes Graph clearing and outer
request processing. Both exclude model loading and the initial decoding and
resizing of all images.

`--constrained-head` selects the LightNav five-position action grammar and is a
condition of the performance result below. Applications that use full-vocabulary
decoding must validate output and performance separately.

For FP16 tracking, `--decode-actions` also returns the checkpoint's decoded
waypoints, stop and visibility flags, and an upstream-compatible response per
frame at `inferences[i].response`. Each waypoint is robot-local
`[forward_m, lateral_left_m, yaw_ccw_rad]`.

For closed-loop simulation, install the upstream `websockets` dependency and run:

```bash
python examples/lightnav_serve.py \
  --checkpoint /path/to/LightNav-0-FP16 \
  --lightnav-source /path/to/LightNav-0-source \
  --host 127.0.0.1 --port 8050
```

The client sends `login`, `reset` at each episode boundary, and a numbered
`next` request with the current RGB image and instruction. Read `data.actions`
after checking the response sequence and status. The R1 service runs one
inference at a time. Each connection has its own frame history and Vision cache.

Pass `--reuse-episode-graphs` for W8A16 WebSocket serving to build text graphs
on real requests and retain them across episode resets within a model process.
Previously seen compatible input shapes replay and new shapes build on demand.
Each reset clears that connection's frame history and Vision cache, and every
inference resets the KV position. The service clears the text graph cache when
it needs room for a request that could build new graphs.
This path reserves 36 Graph arenas at startup, with a budget of 32 for text
graphs and four for Vision and the runtime. The measured low-latency W8A16
configuration on R1 uses `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` before starting
the server to control host PyTorch parallelism.

When the opening instruction is known, also pass `--warmup-instruction 'Follow the person in red'`.
The server prepares graphs for growing history lengths on private synthetic frames before listening
and logs the warmup duration. Repeat the option to cover multiple instructions. Live requests still
use the actual frame history and build any uncovered shapes on demand.
With W8A16 Text and Vision weights, add `--optimize-startup-vision` to compute and cache one
visual tubelet for the next frame at frames 4, 6, and 8. This reuses single-tubelet Vision graphs
and shifts some Vision work to the preceding frame.

For FP16 accuracy comparisons, pass `--recompute-vision` to the episode
runner, PTQ evaluator, or WebSocket server. It runs all tubelets in the
current window in a single Vision request to reduce variation from grouping
cached and uncached tubelets. The input history and serial text decode use
the same 9+1 profile. The steady Vision cache hit/miss count is `0/5`.

Use `--stable-vision-cache` to retain the historical Vision cache on FP16.
It caches the main Vision features and the outputs of the first DeepStack
projection. Each request runs ViT only for missed tubelets, then applies
DeepStack GELU, the second projection and pooling in current-window order.
This keeps the steady cache hit/miss count at `4/1`.
The shared eager FP16 Qwen3-VL adapter handles both halves of the DeepStack merger.

To compare against a BF16 reference using FP16 weights and KV cache, pass
`--stable-vision-cache --bf16-logits`. This rounds the scores to BF16 before
greedy token selection. To study Text accumulation independently, `--text-acc32`
selects FP32 accumulation at model load time. The episode runner, PTQ evaluator
and WebSocket server support both options. Offline reports record `bf16_logits`
and `text_linear_acc32`.

## Evaluate customer PTQ episodes

The following command runs the real sliding window from the first frame of
every episode and compares all five generated action tokens with the original
LightNav-0 tokens in `action.json`:

```bash
python examples/lightnav_ptq_evaluate.py \
  --input-root /path/to/hx_ptq_data \
  --checkpoint /path/to/LightNav-0-activation-vision-w8a16 \
  --lightnav-source /path/to/LightNav-0-source \
  --output /outside/the/repository/ptq_evaluation.json
```

The report includes per-position token agreement, steady Vision-cache hit/miss
patterns, and median, mean, and P95 timings for Prepare, Vision, Prefill,
Decode 5, and the complete frame. The
first nine frames grow the available history. Steady timing starts at zero-based
`frame_index=10` (the eleventh image), after excluding the first full-window
Graph build at `frame_index=9`. The `accuracy.by_history_phase` field reports
the sample and match counts for each of those three groups. The offline 4 Hz
gate is a steady mean frame time no greater than 250 ms. With a 91% original
closed-loop success rate and an allowed drop of eight percentage points, the
quantized model must reach at least 83% in closed-loop simulation. Offline token
agreement does not replace that closed-loop result.

## Performance

Test conditions:

- the ordered 35-frame customer sequence;
- nine history frames plus one current frame per request, with 347 prompt
  tokens at the full window;
- a steady 4/1 Vision cache result, with tubelet prefetch and previous-request
  token drafts disabled;
- W8A16 for all 252 Text projections and the Vision Encoder, with the
  five-position grammar head;
- medians over the 25 steady requests where `frame_index >= 10`;
- model loading, initial image processing, and window filling excluded from the
  steady result.

| Run | Prepare | Vision | Prefill | Decode 5 | Total | Frame total | Output equality |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full FP16 | 17.736 ms | 75.981 ms | 139.914 ms | 210.631 ms | **444.629 ms** | **447.406 ms** | Reference |
| Activation-aware Text W8 + Vision W8, cold run 1 | 16.757 ms | 29.608 ms | 91.199 ms | 115.749 ms | **254.346 ms** | **255.810 ms** | 35/35 frames, 175/175 tokens |
| Activation-aware Text W8 + Vision W8, cold run 2 | 16.671 ms | 30.099 ms | 91.299 ms | 115.850 ms | **254.227 ms** | **256.213 ms** | 35/35 frames, 175/175 tokens |

Stage medians are computed independently and may not add up exactly to the
median Total.

The complete summary is in
[`benchmark_results/lightnav_activation_w8_20261118/summary.json`](../benchmark_results/lightnav_activation_w8_20261118/summary.json).

## Correctness and limits

The runner compares the pooler and DeepStack features from cached and recomputed
paths with an FP16 maximum absolute tolerance of `1e-3`. If the check fails, do
not loosen the tolerance. First verify that the RhinoForge commit,
`rpu_backend.so`, runtime operator assets, and model checkpoint match.

Equality across these 35 frames and 175 tokens proves token-level parity only
for this offline sample. Calibration and output-boundary corrections were both
derived from this set, so independent data and closed-loop navigation
success-rate evaluation remain required.

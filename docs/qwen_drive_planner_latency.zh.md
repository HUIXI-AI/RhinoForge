# Qwen-Drive-1.0-4B 规划复测

[当前四条路径耗时与输出检查](qwen_drive_inference_latency.zh.md#当前耗时) · [R1 投影算力与带宽分析](qwen_drive_roofline.zh.md)

## 测试配置

使用官方场景 `a53176b07ad432affda912ef26737f02-149` 的 12 张原始相机帧，保持官方尺寸、`planner-sft` 权重、10 步采样和单条 50 路点输出。VLM 主投影使用 W8A16，规划头使用 FP16。不要设置 `--planner-image-pixels` 或 `--planner-steps`。

按[演示说明](../examples/configs/qwen3_5/README.md#qwen-drive-tasks)准备模型和数据，将官方源码的 `src/` 加入 `PYTHONPATH`。使用同一提交的 Python 和原生库，确保尾层权重与残差缩放匹配。板测通过 `RPU_KERNEL_LIB_PATH_EXPANSION` 加载含 `wall_qwen35_gdn_chunk_step8_h2c64d128` 的扩展库。缺少该内核时预填充会使用分步实现。

## 复测命令

在仓库根目录执行。将 `--task direct` 改成 `--task reasoning` 可复测推理后规划。

```bash
QWEN3_5_VISION_ALLOW_NUMERIC_BLOCKED=1 QWEN3_5_QUANT_ALLOW_UNCERTIFIED=1 \
python -m examples.runners.qwen_drive \
  --checkpoint "$RPU_MODEL_CACHE/Qwen-Drive-1.0-4B" \
  --demo-root "$QWEN_DRIVE_SOURCE/data/demo" \
  --task direct --planner planner-sft --backbone rpu \
  --planner-projection-attention rpu-full --vlm-w8a16 \
  --threads 8 --warmup 2 --runs 5
```

以 `end_to_end_latency` 为准，包含读帧和预处理。运行器另报 `preprocessing_latency`、预处理后的 `total_latency` 和规划头的 `head_latency`。视觉与文本分项分别对 `fuse_visual_embeds` 和 `run_qwen3_5_text` 计时。

对照时用 `--output` 分别保存 `rpu-full` 和 `rpu-resident` 的结果。检查每条轨迹的 50 个点是否有限、XY 是否重合，并按相同时间步比较车体坐标系中的 XY 欧氏距离。推理后规划还需核对生成的 token 序列。固定缩放仅按 `planner-sft` 验证，其他场景的数值范围仍需检查。

from types import SimpleNamespace

import pytest
import torch

from rpu_backend.api.cache import RPUCache
from rpu_backend.api import qwen_drive_bev
from rpu_backend.api.qwen_drive import (
    _encode_planner_images, _encode_voxels_cpu, _planner_cache, _reasoning_token, _voxel_pool_cpu,
    infer_bev_features,
)
from rpu_backend.api.qwen_drive_bev import BEVConv3dOnRPU, _bilinear_neighbors
from rpu_backend.api.qwen_drive_planner import (
    _PlannerLinear, _pack_attention_cache, _prepare_attention_cache, _unpack_cache_block,
    _pack_resident_ffn, _write_cache_blocks,
)
from rpu_backend.api.qwen3_5_cache import Qwen3_5Cache
from rpu_backend.runtime.weights import transform_linear_weight


def test_reasoning_minimum_masks_both_endings_without_mutating_logits():
    logits = torch.tensor([[[1., 4., 1., 3.]]], dtype=torch.float16)
    assert _reasoning_token(logits, [1, 3], True) == 0
    assert _reasoning_token(logits, [1, 3], False) == 1
    assert _reasoning_token(logits, [0, 3], True) == 1
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_linear_host"),
                    reason="requires the native Planner projection operator")
@pytest.mark.parametrize(("k", "n"), [(1024, 10240), (3584, 1024)])
def test_planner_projection_preserves_column_order_on_buffer_reuse(k, n):
    generator = torch.Generator().manual_seed(42)
    weights = torch.randn(n, k, dtype=torch.float16, generator=generator) / k**0.5
    weights = transform_linear_weight(weights, 1).to("rpu")
    rows = torch.randn(k, 50, generator=generator).t()
    activation = torch.empty((50, k), device="rpu", dtype=torch.float16)
    output = torch.empty((50, n), device="rpu", dtype=torch.float16)
    project = torch.ops.rpu.qwen_drive_planner_linear_host
    with torch.inference_mode():
        expected = torch.ops.rpu.linear_with_accumulation(
            rows.half().to("rpu"), weights, None, 1, 8, True,
        ).cpu().float()
        first = project(rows, weights, activation, output)
        second = project(-rows, weights, activation, output)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, -expected, rtol=0, atol=0)


def test_planner_projection_rescales_only_rows_over_limit():
    projection = _PlannerLinear.__new__(_PlannerLinear)
    torch.nn.Module.__init__(projection)
    projection.input_limit = 10
    projection.output_size = 2
    projection.project_host = lambda rows, _: rows.half().float()
    projection.packed = projection.bias = None
    rows = torch.tensor([[-80.0, 3.11], [5.01, 2.0]]).repeat(25, 1)
    reference_scale = (rows.abs().amax(dim=-1, keepdim=True) / 10).clamp_min(1)
    expected = (rows / reference_scale).half().float() * reference_scale
    torch.testing.assert_close(projection(rows), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_condition"),
                    reason="requires the native Planner conditioning operator")
def test_planner_condition_groups_different_weights_in_order():
    rng = torch.Generator().manual_seed(42)
    weights = [transform_linear_weight(torch.randn(6144, 1024, generator=rng).half(), 1).to("rpu")
               for _ in range(3)]
    rows = torch.randn(1024, 10, generator=rng).t()
    with torch.inference_mode():
        expected = torch.stack([torch.ops.rpu.linear_with_accumulation(
            rows.half().to("rpu"), weight, None, 1, 8, True,
        ).cpu().float() for weight in weights])
        actual = torch.ops.rpu.qwen_drive_planner_condition(rows, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_device_mlp"),
                    reason="requires the native Planner MLP")
def test_planner_query_mlp_preserves_all_50_rows():
    rng = torch.Generator().manual_seed(627)

    def tensor(*shape):
        return torch.randn(shape, generator=rng).mul_(0.02).half()

    x = tensor(50, 7168).to("rpu")
    first, second = [transform_linear_weight(tensor(1024, width), 1).to("rpu")
                     for width in (7168, 1024)]
    b0, b1 = (tensor(1024).to("rpu") for _ in range(2))
    linear = torch.ops.rpu.linear_with_accumulation
    hidden = torch.nn.functional.silu(linear(x, first, b0, 1, 8, True))
    expected = linear(hidden, second, b1, 1, 8, True)
    actual = torch.ops.rpu.qwen_drive_planner_device_mlp(x, first, second, b0, b1)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_resident_prefix"),
                    reason="requires the native Resident Planner graph")
def test_planner_resident_prefix_preserves_identity_residual_across_steps():
    rng = torch.Generator().manual_seed(42)
    rows = torch.randn(50, 1024, generator=rng).half()
    options = {"dtype": torch.float16}
    weights = [torch.zeros(shape, **options).to("rpu")
               for shape in ((12288, 1024), (1024, 4096), (7168, 1024), (1024, 3584))]
    gamma = torch.ones((1, 2560), **options).to("rpu")
    modulation = torch.zeros((1, 6144), **options).to("rpu")
    cos = torch.ones((50, 32), **options).to("rpu")
    sin = torch.zeros((50, 32), **options).to("rpu")
    cache_shape = (1, 4, 1, 16, 8, 16, 16)
    key, value = (torch.zeros(cache_shape, **options).to("rpu") for _ in range(2))
    with torch.inference_mode():
        for expected in (rows, -rows):
            actual = torch.ops.rpu.qwen_drive_planner_resident_prefix(
                expected.to("rpu"), weights, gamma, modulation, cos, sin,
                [key], [value], 7, 1e-6,
            ).cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_fourier"),
                    reason="requires the native full-device Planner")
def test_planner_step_graph_matches_fresh_steps_with_changing_inputs():
    rng = torch.Generator().manual_seed(67)
    def device(*shape):
        return torch.randn(shape, generator=rng).mul_(0.01).half().to("rpu")

    weights = [device(*shape) for shape in (
        (12288, 1024), (1024, 4096), (7168, 1024), (1024, 3584))] * 32
    keys, values = ([device(1, 4, 1, 16, 8, 16, 16)] * 32 for _ in range(2))
    params, modulation = device(32, 2560), device(32, 3, 6144)
    cos, sin, out_w, out_p = device(50, 32), device(50, 32), device(128, 1024), device(1152)
    graph = torch.classes.rpu.QwenDrivePlannerStep(
        weights, params, cos, sin, keys, values, 7, 1e-6, out_w, out_p)
    with torch.inference_mode():
        for step, gain in enumerate((0.1, 0.5, 1.0)):
            hidden, points = device(50, 1024), device(50, 16)
            reference = torch.ops.rpu.qwen_drive_planner_resident_prefix(
                hidden, weights, params, modulation, cos, sin, keys, values, 7, 1e-6,
                out_w, out_p, points, gain, step)
            actual = graph.run(hidden, modulation, points, step, gain)
            torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_gather_text"),
                    reason="requires native Direct Planner token embedding")
def test_drive_device_embedding_preserves_text_rows_across_image_gaps():
    rng = torch.Generator().manual_seed(42)
    vocab = torch.randn((256, 256), generator=rng).half()
    ids = torch.arange(143).unsqueeze(0) % 200
    ids[:, 20:26] = ids[:, 69:77] = 255
    text = ids != 255
    actual = torch.ops.rpu.qwen_drive_gather_text(vocab.to("rpu"), ids, 255).cpu()
    torch.testing.assert_close(actual[text], vocab[ids[text]], rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_resident_prefix"),
                    reason="requires the RPU tensor bridge")
def test_planner_strided_copy_reads_latest_device_coordinates():
    rng = torch.Generator().manual_seed(42)
    for _ in range(3):
        raw = torch.randn(50, 16, generator=rng).half()
        expected = raw * 2
        src = raw.to("rpu") * 2
        packed = src[:, :3].contiguous()
        torch.testing.assert_close(packed.cpu(), expected[:, :3], rtol=0, atol=0)
        dst = raw.to("rpu") * -2
        dst[:, 1:4].copy_(packed)
        expected_dst = raw * -2
        expected_dst[:, 1:4] = expected[:, :3]
        torch.testing.assert_close(dst.cpu(), expected_dst, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_fourier"),
                    reason="requires native waypoint Fourier features")
def test_planner_fourier_keeps_sine_and_cosine_together_for_each_coordinate():
    rng = torch.Generator().manual_seed(42)
    frequencies = torch.logspace(0, 2, steps=16).mul(2 * torch.pi).half()
    device_freq = frequencies.to("rpu")
    for _ in range(3):
        rows = torch.randn(50, 16, generator=rng).half()
        angles = (rows[:, :3].reshape(150, 1) * frequencies).to("rpu")
        expected = torch.cat((angles.sin().cpu(), angles.cos().cpu()), dim=-1).reshape(1, 50, 96)
        actual = torch.ops.rpu.qwen_drive_planner_fourier(rows.to("rpu"), device_freq)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_pad_noise"),
                    reason="requires RPU waypoint noise packing")
def test_planner_noise_preserves_all_coordinates_on_reuse():
    rng = torch.Generator().manual_seed(42)
    for scale in (1.0, 0.5, 1.0):
        source = torch.randn(1, 50, 3, generator=rng)
        expected = torch.nn.functional.pad(source[0].half() * scale, (0, 13))
        for noise in (source, source.half().to("rpu") * 1.0):
            actual = torch.ops.rpu.qwen_drive_planner_pad_noise(noise, scale)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_trajectory_units"),
                    reason="requires native Device Planner coordinate conversion")
def test_drive_device_history_references_origin_and_wraps_heading():
    poses = torch.zeros((3, 16), dtype=torch.float16)
    poses[:, :3] = torch.tensor([[2., -3., 3.], [4., 1., -3.], [0., -5., 2.]])
    parameters = torch.ones((2, 16), dtype=torch.float16)
    parameters[0, :3] = torch.tensor([0.5, 0.25, 0.5])
    parameters[1].zero_()
    parameters[1, 2] = 1
    expected = poses[:, :3].float() - poses[:1, :3].float()
    expected[:, 2] = (expected[:, 2] + torch.pi).remainder(2 * torch.pi) - torch.pi
    expected *= parameters[0, :3].float()
    actual = torch.ops.rpu.qwen_drive_planner_trajectory_units(
        poses.to("rpu"), parameters.to("rpu"), True,
    ).cpu()[:, :3].float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.004)


def test_planner_shared_cache_reads_only_live_tail_rows():
    key = torch.arange(16 * 4 * 256, dtype=torch.float16).reshape(1, 16, 4, 256)
    value = -key
    packed = _pack_attention_cache(key, value, torch.ones(()))
    tail_key, tail_value = _unpack_cache_block(*packed, 9)
    torch.testing.assert_close(tail_key, key[:, :9], rtol=0, atol=0)
    torch.testing.assert_close(tail_value, value[:, :9], rtol=0, atol=0)


def test_planner_mapped_suffix_matches_packing_and_zeroes_padding():
    generator = torch.Generator().manual_seed(42)
    key = torch.randn(1, 59, 4, 256, generator=generator)
    value = torch.randn(key.shape, generator=generator)
    scale = torch.tensor(2.0)
    ref_k, ref_v = _pack_attention_cache(key, value, scale)
    packed_k = torch.full_like(ref_k, float("nan"))
    packed_v = torch.full_like(ref_v, float("nan"))
    _write_cache_blocks(packed_k.view(4, 16, 4, 2, 16, 16).permute(0, 4, 2, 3, 1, 5), key)
    _write_cache_blocks(packed_v.view(4, 16, 4, 2, 16, 16).permute(0, 5, 2, 3, 1, 4), value / scale)
    torch.testing.assert_close(packed_k, ref_k, rtol=0, atol=0)
    torch.testing.assert_close(packed_v, ref_v, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_pack_suffix"),
                    reason="requires the native Planner suffix packing operator")
@pytest.mark.parametrize("prefix", [0, 9, 15])
def test_planner_native_suffix_preserves_partial_prefix(prefix):
    rng = torch.Generator().manual_seed(42)
    query = torch.randn(1, 16, 50, 256, generator=rng).transpose(1, 2)
    key = torch.randn(1, 2 * (prefix + 50), 4, 256, generator=rng)[:, ::2]
    value = torch.randn(1, 2 * (prefix + 50), 4, 256, generator=rng)[:, ::2]
    packed_k, packed_v = _pack_attention_cache(key, value, 1)
    out_query = torch.empty((8, 50, 2, 256), dtype=torch.float16)
    out_key, out_value = torch.full_like(packed_k, float("nan")), torch.full_like(packed_v, float("nan"))
    if prefix:
        prefix_k, prefix_v = _pack_attention_cache(key[:, :prefix], value[:, :prefix], 1)
        out_key[:, :1].copy_(prefix_k)
        out_value[:, :1].copy_(prefix_v)
    torch.ops.rpu.qwen_drive_planner_pack_suffix(
        query, key[:, prefix:], value[:, prefix:], out_query, out_key, out_value, prefix,
    )
    torch.testing.assert_close(out_query, query.half().reshape(50, 8, 2, 256).transpose(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(out_key, packed_k, rtol=0, atol=0)
    torch.testing.assert_close(out_value, packed_v, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_rms_rotary"),
                    reason="requires the native Planner RMS/rotary operator")
def test_planner_rms_rotary_preserves_float32_operations():
    rng = torch.Generator().manual_seed(42)
    rows = torch.randn(1, 4, 50, 256, generator=rng).transpose(1, 2)
    weight = torch.randn(256, generator=rng)
    cos = torch.randn(1, 50, 1, 64, generator=rng).cos()
    sin = torch.randn(1, 50, 1, 64, generator=rng).sin()
    eps = 1e-6
    normalized = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + eps) * weight
    low, high = normalized[..., :64].chunk(2, dim=-1)
    rotated = normalized[..., :64] * cos + torch.cat((-high, low), dim=-1) * sin
    expected = torch.cat((rotated, normalized[..., 64:]), dim=-1)
    actual = torch.ops.rpu.qwen_drive_planner_rms_rotary(rows, weight, cos, sin, eps)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_parallel_planner_images_keep_camera_and_timestamp_order():
    frames = [10, 20, 30, 40]
    scene = SimpleNamespace(num_camera_frames=2, frames_in_order=lambda: frames)
    processor = SimpleNamespace(
        config=SimpleNamespace(history_image_pixels=1, current_image_pixels=2), merge_size=2,
        _patchify=lambda frame, budget: (torch.tensor([[frame, budget]]), (2, 2 * budget)),
    )
    pixels, grids, tokens = _encode_planner_images(processor, scene)
    assert pixels.tolist() == [[10, 1], [20, 2], [30, 1], [40, 2]]
    assert grids.tolist() == [[1, 2, 2], [1, 2, 4], [1, 2, 2], [1, 2, 4]]
    assert tokens == [1, 2, 1, 2]


def test_planner_refill_preserves_kv_storage_and_resets_gdn():
    cache = Qwen3_5Cache(2, 1, 32, 1, 16, ["full_attention", "linear_attention"],
                        1, 16, 16, 8, 1, device="cpu")
    cache.update_position(8)
    keys, values = cache.get_cache(0)
    keys.fill_(2)
    values.fill_(3)
    cache.recurrent_states[1].fill_(4)
    cache.conv_states[1].fill_(5)

    cache._reset_for_full_prefill()

    assert cache.position == cache.seen_tokens == 0
    assert (keys == 2).all() and (values == 3).all()
    assert not cache.recurrent_states[1].any() and not cache.conv_states[1].any()


def test_planner_cache_preserves_live_positions_and_original_heads(monkeypatch):
    cache = RPUCache(2, 1, 32, 8, 64, attn_tp=8, device="cpu")
    cache.position = 5
    keys, values = cache.get_cache(1)
    logical_keys = torch.randn(1, 4, 32, 64, dtype=keys.dtype).repeat_interleave(2, 1)
    logical_values = torch.randn_like(logical_keys[:, ::2]).repeat_interleave(2, 1)
    keys.copy_(logical_keys.reshape(1, keys.shape[4], keys.shape[2], keys.shape[1],
                                    keys.shape[5], keys.shape[3], keys.shape[6])
               .permute(0, 3, 2, 5, 1, 4, 6))
    values.copy_(logical_values.reshape(1, values.shape[4], values.shape[2], values.shape[1],
                                        values.shape[6], values.shape[3], values.shape[5])
                 .permute(0, 3, 2, 5, 1, 6, 4))
    tensor_to = torch.Tensor.to
    copied_blocks = []

    def record_transfer(tensor, *args, **kwargs):
        if tensor.ndim == 7:
            copied_blocks.append(tensor.shape[1])
        return tensor_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record_transfer)
    (read_keys, read_values), = _planner_cache(cache, [1], 4)
    assert copied_blocks == [1, 1]
    keys.zero_()
    values.zero_()
    torch.testing.assert_close(read_keys, logical_keys[:, ::2, :5].transpose(1, 2))
    torch.testing.assert_close(read_values, logical_values[:, ::2, :5].transpose(1, 2))


def test_voxel_pool_sums_sweeps_and_depth_within_each_camera():
    features = torch.tensor([[[[[2, 4]]], [[[3, 5]]], [[[7, 11]]], [[[13, 17]]]]])
    depths = torch.tensor([[[[0.5, 0.5]], [[1.0, 1.0]]]]).repeat(4, 1, 1, 1)
    mask = torch.ones((1, 2, 2, 2, 1, 2), dtype=torch.bool)
    mask[0, 1, 0, 0, 0, 1] = False
    coordinates = torch.zeros((*mask.shape, 4), dtype=torch.int32)
    coordinates[..., 1, 0, 1, -1] = 1
    actual = _voxel_pool_cpu(features.float(), depths, coordinates, mask, (1, 1, 2))
    expected = torch.tensor([[[[[[15.5], [15.0]]]], [[[[35.0], [22.0]]]]]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bev_rejects_nonfinite_scores_before_decoding():
    def forward(_vit, _llm, _metadata):
        return {"occ_pred": torch.tensor(float("nan"))}

    features = torch.zeros(1)
    head = SimpleNamespace(bev_modeling=forward)
    with pytest.raises(ValueError, match="nonfinite scores"):
        infer_bev_features(head, features, features, {})


def test_bev_convolution_retains_depth_neighbors_across_slices():
    layers = torch.nn.Sequential(*[
        torch.nn.Sequential(torch.nn.Conv3d(2, 2, 3, padding=1),
                            torch.nn.BatchNorm3d(2), torch.nn.ReLU())
        for _ in range(2)
    ]).eval()
    volume = torch.randn(1, 2, 11, 4, 3)
    with torch.inference_mode():
        torch.testing.assert_close(_encode_voxels_cpu(volume, layers), layers(volume))


def test_bev_half_resolution_restores_scores_before_class_selection():
    from examples.runners.qwen_drive import _use_half_resolution_occupancy

    transformer = SimpleNamespace(occ_voxel_size=(0.4, 0.4, 6.4), nuplan_occ_voxel_size=(0.5, 0.5, 0.5),
                                  occ_pred_head=torch.nn.Identity())
    _use_half_resolution_occupancy(transformer)
    assert transformer.occ_voxel_size == (0.8, 0.8, 6.4)
    assert transformer.nuplan_occ_voxel_size == (1, 1, 0.5)
    scores = torch.randn(1, 100, 100, 2, 3)
    actual = transformer.occ_pred_head(scores)
    assert actual.shape == (1, 200, 200, 2, 3)
    expected = torch.nn.functional.interpolate(scores[..., 1, 2].unsqueeze(1), size=(200, 200),
                                               mode="bilinear", align_corners=False)
    torch.testing.assert_close(actual[..., 1, 2], expected[:, 0])


def test_bev_upsampling_preserves_transposed_convolution_layout(monkeypatch):
    from rpu_backend.api import qwen_drive_planner

    monkeypatch.setattr(qwen_drive_planner, "_PlannerLinear", lambda linear: linear)
    layer = torch.nn.ConvTranspose2d(16, 8, 2, stride=2)
    inputs = torch.randn(2, 16, 3, 5)
    with torch.inference_mode():
        torch.testing.assert_close(qwen_drive_bev._BEVUpsample(layer)(inputs), layer(inputs))


def test_bev_bilinear_neighbors_preserve_zero_padding_and_axis_order():
    image = torch.arange(15, dtype=torch.float32).reshape(1, 1, 3, 5)
    grid = torch.tensor([[[[-1.0, -1.0], [0.25, -0.4]], [[1.1, 0.9], [3.0, -2.0]]]])
    indices, weights = _bilinear_neighbors(grid, 3, 5)
    sampled = (image.flatten()[indices.long()] * weights).sum(-1).unsqueeze(1)
    expected = torch.nn.functional.grid_sample(image, grid, align_corners=False)
    torch.testing.assert_close(sampled, expected)


def test_bev_sampling_dispatch_works_in_inference_mode(monkeypatch):
    features = torch.ones(8, 32, 3, 5)
    grid = torch.zeros(8, 2, 3, 2)
    expected = torch.zeros(8, 32, 2, 3)
    monkeypatch.setattr(qwen_drive_bev, "_sample_grid", lambda _features, _grid: expected)
    with torch.inference_mode(), qwen_drive_bev.BEVSamplingOnRPU():
        assert torch.nn.functional.grid_sample(features, grid, align_corners=False) is expected


@pytest.mark.parametrize("height,width", [(35, 67), (50, 50)])
def test_rpu_bev_convolution_preserves_strided_tile_edges(monkeypatch, height, width):
    tensor_to = torch.Tensor.to

    def host_transfer(tensor, *args, **kwargs):
        if args and args[0] == "rpu":
            args = ("cpu", *args[1:])
        if kwargs.get("device") == "rpu":
            kwargs["device"] = "cpu"
        return tensor_to(tensor, *args, **kwargs)

    def host_conv(values, weights, bias, stride, padding, dilation, cores):
        assert cores == 8
        return torch.nn.functional.conv2d(
            values.float().permute(0, 3, 1, 2), weights.float().permute(0, 3, 1, 2),
            bias, stride, padding, dilation,
        ).permute(0, 2, 3, 1)

    monkeypatch.setattr(torch.Tensor, "to", host_transfer)
    monkeypatch.setattr(torch.ops.rpu, "conv2d_mc_nhwc", host_conv, raising=False)
    monkeypatch.setattr(torch.ops.rpu, "release_conv2d_spm_cache", lambda: None, raising=False)
    conv = torch.nn.Conv3d(16, 32, 3, stride=(1, 2, 2), padding=1, bias=False).eval()
    volume = torch.randn(1, 16, 16, height, width)
    with torch.inference_mode():
        actual = BEVConv3dOnRPU(conv)(volume)
        torch.testing.assert_close(actual, conv(volume), atol=0.002, rtol=0.002)


def test_planner_attention_packs_rotated_keys_and_transposes_values():
    key = torch.arange(18 * 4 * 256, dtype=torch.float32).view(1, 18, 4, 256) / 256
    value = key * 4096
    packed_k, packed_v, scale = _prepare_attention_cache(key, value)
    unpacked_k = packed_k.permute(0, 1, 5, 4, 3, 6, 2).reshape(1, 32, 8, 256)
    unpacked_v = packed_v.permute(0, 1, 6, 4, 3, 5, 2).reshape(1, 32, 8, 256)
    torch.testing.assert_close(unpacked_k[:, :18], key.half().repeat_interleave(2, dim=2))
    torch.testing.assert_close(unpacked_v[:, :18].float() * scale,
                               value.repeat_interleave(2, dim=2), atol=1, rtol=5e-4)
    assert not unpacked_k[:, 18:].any()
    assert not unpacked_v[:, 18:].any()


@pytest.mark.parametrize("prefix_rows", [32, 41])
def test_planner_packed_suffix_matches_full_attention_cache(prefix_rows):
    generator = torch.Generator().manual_seed(42)
    key = torch.randn((1, prefix_rows + 50, 4, 256), generator=generator)
    value = torch.randn(key.shape, generator=generator) * 45000
    expected_k, expected_v, scale = _prepare_attention_cache(key, value)
    boundary = prefix_rows // 16 * 16
    prefix = _pack_attention_cache(key[:, :boundary], value[:, :boundary], scale)
    suffix = _pack_attention_cache(key[:, boundary:], value[:, boundary:], scale)
    torch.testing.assert_close(torch.cat((prefix[0], suffix[0]), dim=1), expected_k, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((prefix[1], suffix[1]), dim=1), expected_v, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_top1"), reason="requires RPU tile reduction")
def test_drive_top1_chooses_first_across_tiles():
    logits = torch.full((1, 248320), -4., dtype=torch.float16)
    for index in (248319, 15520, 15519, 15, 0):
        logits[0, index] = 2
        assert torch.ops.rpu.qwen_drive_top1(logits.to("rpu")).item() == index


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_patchify"), reason="requires RPU camera layout")
def test_drive_patchify_matches_temporal_and_spatial_order():
    images, expected = [], []
    grids = [14, 14, 18, 32, 32, 56]
    rng = torch.Generator().manual_seed(42)
    for h, w in zip(grids[::2], grids[1::2]):
        image = torch.randint(256, (3, h * 16, w * 16), generator=rng).float()
        images.append(image.flatten())
        rgb = (image / 255 - 0.5) * 2
        patches = rgb[:, None].expand(-1, 2, -1, -1).reshape(3, 2, h // 2, 2, 16, w // 2, 2, 16)
        expected.append(patches.permute(2, 5, 3, 6, 0, 1, 4, 7).reshape(-1, 1536))
    planes = torch.cat(images).half().to("rpu")
    actual = torch.ops.rpu.qwen_drive_patchify(planes, grids)
    torch.testing.assert_close(actual.cpu(), torch.cat(expected).half(), atol=0.0005, rtol=0)
    with pytest.raises(RuntimeError, match="camera grids"):
        torch.ops.rpu.qwen_drive_patchify(planes, grids[:2])


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_bev_norm"), reason="requires RPU camera feature taps")
def test_drive_bev_norm_preserves_camera_grid_and_skips_prompt_rows():
    norm = torch.ops.rpu.qwen_drive_bev_norm
    rng = torch.Generator().manual_seed(42)
    for width in (1024, 2560):
        x = torch.randn(1792, width, generator=rng).half()
        weight = torch.ones(width, dtype=torch.float16)
        if width == 1024:
            bias = torch.zeros_like(weight).to("rpu")
            starts = [0, 896]
            y = torch.nn.functional.layer_norm(x.float(), (width,), eps=1e-6)
            y = y.view(16, 28, 2, 2, width).transpose(1, 2).reshape(-1, width)
        else:
            bias = None
            starts = [2, 451]
            y = torch.nn.functional.rms_norm(torch.cat([x[i:i+448] for i in starts]).float(),
                                             (width,), eps=1e-6)
        result = norm(x.to("rpu"), weight.to("rpu"), bias, starts, 1e-6)
        torch.testing.assert_close(result.cpu().float(), y, atol=0.008, rtol=0.003)


def test_planner_rescales_only_linear_swiglu_branch_in_block_26():
    logical = torch.arange(16, dtype=torch.float16).repeat_interleave(448)[:, None].expand(-1, 1024)
    weight = transform_linear_weight(logical.contiguous(), 1)
    down = torch.ones(4, dtype=torch.float16)
    for index in (24, 25, 26):
        packed, reduced = _pack_resident_ffn(weight, down, index)
        paired = packed.view(56, 64, 8, 16, 16).permute(2, 0, 3, 1, 4)
        torch.testing.assert_close(paired[:, 0, 0, 0, 0], torch.arange(8).half(), rtol=0, atol=0)
        expected = torch.arange(8, 16).half() * (2.0 ** -14 if index == 25 else 1)
        torch.testing.assert_close(paired[:, 28, 0, 0, 0], expected, rtol=0, atol=0)
        assert (reduced == (2.0 ** -7 if index == 25 else 1)).all()


def test_drive_bev_labels_follow_class_axes_and_first_tie():
    occ = torch.tensor([[[[[1., 4., 4.], [1., 0., 0.]]]]])
    seg = torch.tensor([[[[0., 1.]], [[2., 1.]], [[1., 1.]]]])

    class BEV:
        head = SimpleNamespace(get_bboxes=lambda *_: [{}])

        def __call__(self, *_):
            return {"occ_pred": occ, "seg_preds": seg}

    result = infer_bev_features(SimpleNamespace(bev_modeling=BEV()), torch.zeros(1), torch.zeros(1), {})
    assert result["occ"].tolist() == [[[1, 0]]]
    assert result["map"].tolist() == [[1, 0]]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_drive_camera_finite_check(invalid):
    from rpu_backend.api.qwen_drive import _finite_features

    assert _finite_features(torch.tensor([0., -1., 2.]))
    assert not _finite_features(torch.tensor([0., invalid, 2.]))


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_planner_device_mlp"), reason="requires device MLP")
def test_drive_ego_padding_and_packed_waypoints():
    rng = torch.Generator().manual_seed(13)
    first, second = [transform_linear_weight(
        (torch.randn(1024, cols, generator=rng) * 0.02).half(), 1,
    ).to("rpu") for cols in (16, 1024)]
    bias = torch.zeros(1024, dtype=torch.float16).to("rpu")
    x = torch.randn(1, 8, generator=rng).half()
    mlp = torch.ops.rpu.qwen_drive_planner_device_mlp
    actual = mlp(x.to("rpu"), first, second, bias, bias)
    expected = mlp(torch.nn.functional.pad(x, (0, 8)).to("rpu"), first, second, bias, bias)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    project = _PlannerLinear(torch.nn.Linear(3, 1024), device_activations=True)
    points = torch.randn(50, 3, generator=rng).half()
    padded = torch.nn.functional.pad(points, (0, 13))
    torch.testing.assert_close(project(points.to("rpu")).cpu(), project(padded.to("rpu")).cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.ops.rpu, "qwen_drive_waypoint_queries"), reason="requires RPU query packing")
def test_drive_query_packing_repeats_only_singleton_rows():
    times = torch.randn(10, 1024).half()
    device_times = times.to("rpu")
    parts = [torch.randn(n, 1024).half() for n in (50, 50, 1, 1, 50, 1, 1)]
    devices = [x.to("rpu") for x in parts]
    for step in (0, 9):
        parts[2] = times[step]
        devices[2] = device_times[step]
        expected = torch.cat([x.expand(50, 1024) for x in parts], dim=-1).unsqueeze(0)
        actual = torch.ops.rpu.qwen_drive_waypoint_queries(devices)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="component"):
        torch.ops.rpu.qwen_drive_waypoint_queries(devices[::-1])


def test_drive_single_bev_ref_returns_all_tasks_in_one_call():
    import numpy as np
    from examples.runners.qwen_drive import _BEV_FULL_REF, _bev_ref_head

    calls = []

    def run(ref, arrays, shapes):
        calls.append(ref)
        assert len(arrays) == 2
        assert shapes == ((6, 1, 900, 7), (6, 1, 900, 10), (1, 200, 200, 16, 10), (1, 6, 200, 400))
        return [np.array([i], dtype=np.float32) for i in (1, 2, 3, 4)]

    forward = _bev_ref_head(SimpleNamespace(engine_type=object, run=run), _BEV_FULL_REF)
    output = forward(torch.ones(1), torch.ones(1), {})
    assert calls == [_BEV_FULL_REF]
    assert {k: v.item() for k, v in output.items()} == {
        "all_cls_scores": 1, "all_bbox_preds": 2, "occ_pred": 3, "seg_preds": 4,
    }


def test_drive_single_bev_ref_rejects_empty_occupancy():
    import numpy as np
    from examples.runners.qwen_drive import _BEV_FULL_REF, _bev_ref_head

    outputs = [np.ones(1), np.ones(1), np.zeros(1), np.ones(1)]
    executor = SimpleNamespace(engine_type=object, run=lambda *args: outputs)
    with pytest.raises(RuntimeError, match="all-zero occ_pred"):
        _bev_ref_head(executor, _BEV_FULL_REF)(torch.ones(1), torch.ones(1), {})


def test_bev_geometry_padding_and_capacity():
    import numpy as np
    from examples.runners.qwen_drive_geometry import geometry
    from scripts.qwen_drive.voxel_pool import BUCKET_ROWS, voxel_tables

    points, sources, rows = voxel_tables(np.array([0, 1, 1792]), np.array([0, 1, 0]), np.array([5, 6, 6]))
    assert rows[[5, 6, 7]].tolist() == [0, BUCKET_ROWS[0], sum(BUCKET_ROWS) - 1]
    assert (points[0], sources[0]) == (0, 0)  # A real sample at depth index zero.
    assert (points[-1], sources[-1]) == (0, 1)  # In-range padding for an empty voxel.
    start = BUCKET_ROWS[0]
    assert points[start:start + 2].tolist() == [1, 1792]
    assert sources[start:start + 2].tolist() == [1, 0]
    # Interleaved destinations retain point order, including a partially filled width-4 row.
    points, sources, rows = voxel_tables(np.arange(6), np.arange(10, 16), np.array([8, 2, 8, 3, 8, 2]))
    assert rows[[3, 2, 8]].tolist() == [0, BUCKET_ROWS[0], sum(BUCKET_ROWS[:2])]
    start = BUCKET_ROWS[0] + 2 * BUCKET_ROWS[1]
    assert points[start:start + 4].tolist() == [0, 2, 4, 0]
    assert sources[start:start + 4].tolist() == [10, 12, 14, 1]
    too_many = np.zeros((1 << (len(BUCKET_ROWS) - 1)) + 1, np.int32)
    with pytest.raises(ValueError, match="exceeds"):
        voxel_tables(too_many, too_many, too_many)
    with pytest.raises(ValueError, match="eight nuPlan"):
        geometry(None, {"dataset_type": "nuplan", "cam_order": list(range(6))})


def test_bev_tables_follow_calibration_not_frame_id(monkeypatch):
    import numpy as np
    from examples.runners import qwen_drive_geometry

    meta = dict(dataset_type="nuplan", cam_order=list(range(8)), img_shape=[(512, 896)] * 8,
                lidar2img=np.zeros((8, 4, 4), np.float32), lidar2ego=np.zeros((8, 4, 4), np.float32))
    monkeypatch.setattr(qwen_drive_geometry, "geometry",
                        lambda _, m: (torch.tensor(m["lidar2img"][0, 0, 0]),))
    prepare = qwen_drive_geometry.geometry_inputs(None)
    first = prepare(meta)
    assert prepare(dict(meta, sample_token="next")) is first
    meta["lidar2img"][0, 0, 0] = 1
    assert prepare(meta)[0].item() == 1
    meta["lidar2img"][0, 0, 0] = 0
    assert prepare(meta)[0].item() == 0


def test_bev_dynamic_ref_preserves_input_types_and_order(monkeypatch, tmp_path):
    import sys
    import numpy as np
    from examples.runners.qwen_drive import _ResidentRefExecutor
    from examples.runners.qwen_drive_geometry import INPUT_NAMES

    class Engine:
        input_infos = [SimpleNamespace(name=name, dtype=t, shape=[1], mem_size=2 if t == 0 else 4)
                       for name, t in zip(INPUT_NAMES, [0, 0, 9, 9, 9, 9, 2, 2, 2])]
        output_num = 4

        def init(self, _):
            return True

        def get_output_info(self, i):
            return SimpleNamespace(name=("cls", "bbox", "occ", "map")[i], shape=[1], dtype=2, mem_size=4)

        def process(self, inputs):
            assert [a.dtype for a in inputs] == [np.float16] * 2 + [np.int32] * 4 + [np.float32] * 3
            return 0

        def get_output(self, i):
            return np.array([i + 1], np.float32)

    monkeypatch.setitem(sys.modules, "py_rrt_engine", SimpleNamespace(
        RhinoInferenceEngine=Engine, RHINO_DTYPE_F32=2, RHINO_DTYPE_F16=0, RHINO_DTYPE_I32=9))
    inputs = [np.ones(1, t) for t in [np.float16] * 2 + [np.int32] * 4 + [np.float32] * 3]
    executor = _ResidentRefExecutor()
    outputs = executor.run(tmp_path / "a.ref", inputs, [(1,)] * 4)
    assert [x.item() for x in outputs] == [1, 2, 3, 4]
    Engine.input_infos[2], Engine.input_infos[3] = Engine.input_infos[3], Engine.input_infos[2]
    with pytest.raises(ValueError, match="tensor order"):
        executor.run(tmp_path / "b.ref", inputs, [(1,)] * 4)

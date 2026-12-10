from types import SimpleNamespace

import pytest
import torch

from rpu_backend.api.cache import RPUCache
from rpu_backend.api.qwen_drive import (
    _encode_voxels_cpu, _planner_cache, _voxel_pool_cpu, infer_bev_features,
)


def test_planner_cache_preserves_live_positions_and_original_heads():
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
    (read_keys, read_values), = _planner_cache(cache, [1], 4)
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

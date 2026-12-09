"""Exercise the two-frame candidate through the public policy and runtime patch."""
from collections import deque
import sys
from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters.pi05 import runtime
from rpu_backend.api.policy import Pi05Policy


@pytest.mark.parametrize("cache_frames", [1, 2])
def test_frame_cache_cadence_invalidation_and_denoise(monkeypatch, cache_frames):
    class Model:
        config = SimpleNamespace(num_inference_steps=5)
        _rpu_fuse_validated = True
        _rpu_fused_denoise_handle = 1

        def sample_actions(self, *args, **kwargs):
            pytest.fail("device call fell back to CPU")

    model = Model()
    monkeypatch.setitem(sys.modules, "lerobot", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lerobot.policies.pi05.modeling_pi05",
                        SimpleNamespace(PI05Pytorch=Model))
    monkeypatch.setitem(runtime._PI05_HANDLES, model, 1)
    profile = {"denoise_unroll": True}
    ready = {"ready_replay_validated": True, "runtime": profile}
    monkeypatch.setitem(runtime._PI05_PREPARED_GRAPH_PROFILES, model, ready)
    monkeypatch.setattr(runtime, "_pi05_graph_runtime_profile", lambda *_: profile)
    monkeypatch.setattr(torch.ops.rpu, "spm_alloc_reset_temporary", lambda: None, raising=False)
    monkeypatch.setattr(runtime, "_resolve_rpu_device", lambda _: None)
    monkeypatch.setattr(runtime, "_sample_noise", lambda _model, _bsize, noise: noise)
    monkeypatch.setattr(runtime, "_apply_kv_cache", lambda *_: None)
    calls = []

    def prefill(_model, images, *args):
        calls.append("refresh")
        return images[0].clone(), None, 1

    def denoise(_model, noise, _mask, kv, *_args):
        calls.append("denoise")
        if noise is None:
            return kv
        if noise < 0:
            raise RuntimeError("denoise failed")
        return kv + noise

    monkeypatch.setattr(runtime, "_prefill_prefix_embs", prefill)
    monkeypatch.setattr(runtime, "_run_denoise_fused", denoise)
    runtime.install_sample_actions_patch()
    camera = "observation.images.front"
    batch = {
        camera: torch.tensor([[1]]), "tokens": torch.tensor([[3]]),
        "mask": torch.tensor([[True]]), "observation.state": torch.zeros(1, 1),
        "camera_mask": torch.tensor([True]),
    }

    def predict(batch, **kw):
        return model.sample_actions(
            [batch[camera]], [batch["camera_mask"]], batch["tokens"], batch["mask"], **kw
        )

    policy = object.__new__(Pi05Policy)
    policy._rpu_ready = True
    policy._cache_frames = cache_frames
    policy._lerobot_policy = SimpleNamespace(
        model=model, config=SimpleNamespace(image_features={camera: None}, chunk_size=1,
                                            max_action_dim=1),
        predict_action_chunk=predict, select_action=predict, _action_queue=deque(),
    )

    def check(refresh, expected, *, noise=None, select=False):
        calls.clear()
        if select:
            output = policy.select_action(batch)
        else:
            output = policy.predict_action_chunk(batch, noise=noise)
        assert calls == (["refresh", "denoise"] if refresh or cache_frames == 1 else ["denoise"])
        assert output.item() == expected

    check(True, 1)
    batch[camera].fill_(2)
    check(False, 4 if cache_frames == 2 else 5, noise=torch.full((1, 1, 1), 3.0))
    check(True, 2)
    batch["observation.state"].fill_(1)
    check(True, 2)
    batch["tokens"].fill_(4)
    check(True, 2)
    batch["camera_mask"].fill_(False)
    check(True, 2)
    policy._lerobot_policy._action_queue = deque()
    check(True, 2, select=True)
    with pytest.raises(RuntimeError, match="denoise failed"):
        policy.predict_action_chunk(batch, noise=torch.full((1, 1, 1), -1.0))
    check(True, 2)
    check(False, 2)

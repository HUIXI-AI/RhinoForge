"""Stream a single FastWAM component from the published checkpoint."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def tensors(stage, assets):
    if stage in ("text", "vae"):
        candidates = list(assets.rglob({"text": "*umt5*.safetensors", "vae": "*VAE*.safetensors"}[stage]))
        if candidates:
            assert len(candidates) == 1, candidates
            with safe_open(candidates[0], framework="pt", device="cpu") as archive:
                for key in archive.keys():
                    if stage != "vae" or key.startswith(("encoder.", "conv1.")):
                        yield key, archive.get_tensor(key)
        else:
            candidates = list(assets.rglob({"text": "*umt5*.pth", "vae": "*VAE*.pth"}[stage]))
            assert len(candidates) == 1, candidates
            state = torch.load(candidates[0], map_location="cpu", mmap=True, weights_only=True)
            for key, tensor in state.items():
                if stage != "vae" or key.startswith(("encoder.", "conv1.")):
                    yield key, tensor
        return
    checkpoint = torch.load(assets / "fastwam_release/libero_uncond_2cam224.pt", map_location="cpu",
                            mmap=True, weights_only=True)
    if stage == "proprio":
        yield from checkpoint["proprio_encoder"].items()
        return
    prefix = f"mixtures.{stage}."
    for key, tensor in checkpoint["mot"].items():
        if key.startswith(prefix):
            yield key.removeprefix(prefix), tensor


if __name__ == "__main__":
    torch.set_num_threads(2)
    stream = sys.stdout.buffer
    count = size = 0
    for key, tensor in tensors(sys.argv[1], Path(sys.argv[2])):
        half = tensor.half().contiguous()
        data = memoryview(half.reshape(-1).view(torch.uint8).numpy())
        stream.write(json.dumps([key, list(half.shape)]).encode() + b"\n")
        stream.write(data)
        count += 1
        size += len(data)
        if count % 50 == 0:
            print(f"Sent {count} weights, {size / 2**30:.2f} GiB", file=sys.stderr, flush=True)
    assert count > 0
    stream.write(b"null\n")
    stream.flush()
    print(f"Sent all {count} weights, {size / 2**30:.2f} GiB", file=sys.stderr, flush=True)

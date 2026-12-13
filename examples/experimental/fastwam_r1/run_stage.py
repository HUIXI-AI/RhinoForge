"""Load the verified checkpoint streams and the fixed LIBERO reference fixtures."""

import hashlib
import json
from math import prod
from pathlib import Path

import torch

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.wan_video_dit import precompute_freqs_cis


def read_bytes(stream, length):
    data = bytearray(length)
    pending = memoryview(data)
    while pending:
        received = stream.readinto(pending)
        if not received:
            raise EOFError(f"Weight stream ended with {len(pending)} bytes missing")
        pending = pending[received:]
    return data


def receive_weights(model, stream, prefix=""):
    expected = model.state_dict()
    state = {}
    while header := stream.readline(8192):
        descriptor = json.loads(header)
        if descriptor is None:
            model.load_state_dict(state, strict=True, assign=True)
            print(f"Loaded all {len(state)} weights", flush=True)
            return model.eval()
        name, shape = descriptor
        name = prefix + name
        if name in state or name not in expected or tuple(expected[name].shape) != tuple(shape):
            raise ValueError(f"Unexpected weight {name} with shape {shape}")
        data = read_bytes(stream, prod(shape) * 2)
        state[name] = torch.frombuffer(data, dtype=torch.float16).reshape(shape)
    raise EOFError("Missing end of weight stream")


def receive_text_archive(model, stream, consume=None):
    expected_sha256 = "d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23"
    digest = hashlib.sha256()
    length = read_bytes(stream, 8)
    header_size = int.from_bytes(length, "little")
    if not 0 < header_size < 1 << 20:
        raise ValueError("Unexpected text checkpoint header length")
    raw_header = read_bytes(stream, header_size)
    digest.update(length)
    digest.update(raw_header)
    header = json.loads(raw_header)
    header.pop("__metadata__", None)
    expected = model.state_dict()
    if header.keys() != expected.keys():
        raise ValueError("Text checkpoint has unexpected tensor names")
    tensors = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
    state = {}
    position = 0
    for index, (key, item) in enumerate(tensors, 1):
        shape = tuple(item["shape"])
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[item["dtype"]]
        start, end = item["data_offsets"]
        if expected[key].shape != shape or start != position or end - start != prod(shape) * dtype.itemsize:
            raise ValueError(f"Invalid text checkpoint shape or offsets for {key}")
        if consume is not None and key == "token_embedding.weight":
            destination = consume(key, None)
            for first in range(0, shape[0], 1024):
                count = min(1024, shape[0] - first)
                raw = read_bytes(stream, count * shape[1] * dtype.itemsize)
                digest.update(raw)
                destination[first:first + count].copy_(torch.frombuffer(raw, dtype=dtype).reshape(count, shape[1]).half())
            del raw
        else:
            raw = read_bytes(stream, end - start)
            digest.update(raw)
            weight = torch.frombuffer(raw, dtype=dtype).reshape(shape).half()
            if consume is None:
                state[key] = weight
            else:
                consume(key, weight)
            del raw, weight
        position = end
        if index % 20 == 0:
            print(f"Received text checkpoint {position / 2**30:.2f} GiB ({index}/{len(header)} weights)", flush=True)
    if stream.read(1) or digest.hexdigest() != expected_sha256:
        raise ValueError("Text checkpoint does not match the published SHA-256")
    if consume is None:
        model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    print(f"Verified text checkpoint SHA-256 and loaded all {len(header)} weights", flush=True)


def receive_expert_range(model, stream, expert, consume=None):
    manifest = json.loads(Path(f"{expert}-range.json").read_text())
    expected = model.state_dict()
    if {key: torch.Size(shape) for key, shape in manifest["weights"]} != {
        key: weight.shape for key, weight in expected.items()
    }:
        raise ValueError(f"Unexpected {expert} expert tensor names or shapes")
    digest = hashlib.sha256()
    state = {}
    received = 0
    for index, (key, shape) in enumerate(manifest["weights"], 1):
        data = read_bytes(stream, prod(shape) * 2)
        digest.update(data)
        weight = torch.frombuffer(data, dtype=torch.bfloat16).reshape(shape).half()
        received += len(data)
        if consume is None:
            state[key] = weight
        else:
            consume(key, weight)
            if index % 100 == 0:
                print(f"Installed {expert} weights {received / 2**30:.2f} GiB ({index}/{len(expected)})", flush=True)
        del data, weight
    if stream.read(1) or digest.hexdigest() != manifest["sha256"]:
        raise ValueError(f"{expert} expert range does not match the verified checkpoint")
    if consume is None:
        model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    print(f"Verified {expert} expert range SHA-256 and loaded all {len(expected)} weights", flush=True)


def error(actual, expected):
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    difference = (actual.float() - expected.float()).abs()
    return {"max_abs": difference.max().item(), "mean_abs": difference.mean().item()}


def setup_action(stream, direct_archive):
    with torch.device("meta"):
        expert = ActionDiT(hidden_dim=1024, action_dim=7, ffn_dim=4096, text_dim=4096, freq_dim=256,
                           eps=1e-6, num_heads=24, attn_head_dim=128, num_layers=30)
    expert.freqs = precompute_freqs_cis(expert.attn_head_dim)
    if direct_archive:
        receive_expert_range(expert, stream, "action")
    else:
        receive_weights(expert, stream)
    return expert


def check_fixture(path):
    fixture = torch.load(path, map_location="cpu", weights_only=True)
    dimensions = {
        "image": ((1, 3, 224, 448), torch.float16),
        "proprio": ((1, 8), torch.float32),
        "image_latents": ((1, 48, 1, 14, 28), torch.float16),
        "attention_mask": ((130, 130), torch.bool),
        "action": ((32, 7), torch.float32),
    }
    for key, (shape, dtype) in dimensions.items():
        actual = fixture[key]
        if actual.shape != shape or actual.dtype != dtype or not torch.isfinite(actual).all():
            raise ValueError(f"{path} has an unsupported {key} tensor")
    if len(fixture["action_steps"]) != 10 or fixture["seed"] != 42:
        raise ValueError(f"{path} does not match the ten-step, seed-42 test profile")
    if not torch.equal(fixture["attention_mask"], policy_attention_mask()):
        raise ValueError(f"{path} has an unsupported attention policy")


def policy_attention_mask():
    mask = torch.ones((130, 130), dtype=torch.bool)
    mask[:98, 98:] = False
    return mask


def action_command(output):
    path = Path("action-normalization.pt")
    if path.is_file():
        coefficients = torch.load(path, map_location="cpu", weights_only=True)
        result = (output.float() - coefficients["offset"]) / coefficients["scale"]
        result[:, -1] = (1 - 2 * result[:, -1]).sign()
        return result
    return None

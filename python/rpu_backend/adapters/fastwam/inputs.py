"""Camera assembly and the dataset transforms used by FastWAM."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from rpu_backend.api.fastwam_config import FastWAMConfig, align


class DatasetStats:
    def __init__(self, path: str | Path, config: FastWAMConfig):
        stats = json.loads(Path(path).read_text(encoding="utf-8"))

        def coefficients(name, size):
            def field(key):
                value = torch.tensor(stats[name]["default"][f"global_{key}"], dtype=torch.float32)
                if value.shape != (size,) or not value.isfinite().all():
                    raise ValueError(f"FastWAM {name} {key} must contain {size} finite values")
                return value

            if config.normalization == "z-score":
                std = field("std")
                if (std < 0).any():
                    raise ValueError(f"FastWAM {name} standard deviation must be nonnegative")
                return 1.0 / (std + 1e-8), -field("mean") / (std + 1e-8)
            low = field("min")
            span = field("max") - low
            if (span < 0).any():
                raise ValueError(f"FastWAM {name} has a reversed range")
            constant = span < 1e-4
            scale = 2.0 / span.masked_fill(constant, 2.0)
            return scale, torch.where(constant, -low, -1.0 - scale * low)

        self.state = coefficients("state", config.state_dim)
        self.action = coefficients("action", config.action_dim)
        self.gripper_index = config.gripper_index

    def normalize_state(self, state):
        scale, offset = self.state
        return (state * scale + offset).clamp(-5.0, 5.0)

    def commands(self, actions):
        scale, offset = self.action
        commands = (actions.float() - offset) / scale
        if self.gripper_index is not None:
            i = self.gripper_index
            commands[:, i] = (1.0 - 2.0 * commands[:, i]).sign()
        return commands


def assemble_cameras(config: FastWAMConfig, images, *, executor=None):
    """Compose row-major RGB cameras using the upstream PIL bilinear resize."""
    import numpy as np
    from PIL import Image

    if len(images) != config.cameras:
        raise ValueError(f"Expected {config.cameras} FastWAM camera views, got {len(images)}")
    raster = np.empty((config.height, config.width, 3), dtype=np.uint8)
    resizes = []
    iterator = iter(images)
    y = 0
    for count, height in zip(config.camera_rows, config.row_heights):
        for i in range(count):
            frame = np.asarray(next(iterator))
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                raise ValueError("FastWAM cameras must contain uint8 RGB images in HWC order")
            cell = raster[y:y + height, i * config.width // count:(i + 1) * config.width // count]
            if frame.shape == cell.shape:
                cell[:] = frame
            else:
                resizes.append((frame, cell))
        y += height

    def resize(job):
        frame, cell = job
        height, width = cell.shape[:2]
        cell[:] = np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))

    if executor is not None and len(resizes) > 1:
        list(executor.map(resize, resizes))
    else:
        for job in resizes:
            resize(job)
    rgb = torch.from_numpy(raster).permute(2, 0, 1).unsqueeze(0)
    return rgb.half() * (2.0 / 255.0) - 1.0


def checked_tensor(value, name, shape, *, allow_batch=False):
    value = torch.as_tensor(value)
    if value.device.type != "cpu":
        raise ValueError(f"FastWAM {name} must be a CPU tensor")
    if allow_batch and value.shape == (1, *shape):
        value = value[0]
    if value.shape != shape or not value.is_floating_point():
        raise ValueError(f"Expected FastWAM {name} of floating-point shape {shape}, got {tuple(value.shape)}")
    return value


def finite_half(value, name):
    value = value.half()
    if not torch.isfinite(value.abs().amax()):
        raise ValueError(f"FastWAM {name} must be finite in FP16")
    return value


def pack_image(config, image):
    image = checked_tensor(image, "image", (3, config.height, config.width), allow_batch=True)
    image = finite_half(image, "image")
    h, w = config.padded_size
    if (config.height, config.width) != (h, w):
        image = F.pad(image, (0, w - config.width, 0, h - config.height))
    # Wan2.2 patchify folds (channel, horizontal offset, vertical offset).
    packed = image.new_zeros(h // 2, w // 2, align(12) + 16)
    for dx in range(2):
        for dy in range(2):
            packed[..., 2 * dx + dy:12:4].copy_(image[:, dy::2, dx::2].permute(1, 2, 0))
    return packed


def pack_state(config, stats, state, normalized):
    state = checked_tensor(state, "state", (config.state_dim,), allow_batch=True).float()
    if not torch.isfinite(state).all():
        raise ValueError("FastWAM state must be finite")
    if not normalized:
        state = stats.normalize_state(state)
    return F.pad(finite_half(state, "state").view(1, -1), (0, align(config.state_dim) - config.state_dim, 0, 15))


def pack_noise(config, noise, seed):
    shape = (config.horizon, config.action_dim)
    if noise is None:
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    else:
        noise = checked_tensor(noise, "noise", shape, allow_batch=True)
    return F.pad(finite_half(noise, "noise"),
                 (0, config.action_pitch - config.action_dim, 0, align(config.horizon) - config.horizon))


def prompt_bucket(context):
    # The text encoder zeroes padded embeddings. Reserve one representative
    # padding row and a distinct final state row in each projected bucket.
    magnitudes = context.abs().amax(dim=-1)
    if not torch.isfinite(magnitudes).all():
        raise ValueError("FastWAM embedding must be finite in FP16")
    active = magnitudes.nonzero()
    end = int(active[-1, 0]) + 1 if active.numel() else 0
    return min(align(end + 2), align(context.size(0) + 1))

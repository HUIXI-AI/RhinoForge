"""Shape and layout rules for first-frame FastWAM action inference."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
import math


def align(n: int, multiple: int = 16) -> int:
    return (n + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class FastWAMConfig:
    height: int
    width: int
    camera_rows: tuple[int, ...]
    action_dim: int
    state_dim: int
    horizon: int = 32
    steps: int = 10
    shift: float = 5.0
    normalization: str = "min/max"
    gripper_index: int | None = None
    text_length: int = 128

    def __post_init__(self):
        object.__setattr__(self, "camera_rows", tuple(self.camera_rows))
        for name in ("height", "width", "action_dim", "state_dim", "horizon", "steps", "text_length"):
            n = getattr(self, name)
            if type(n) is not int or n < 1:
                raise ValueError(f"FastWAM {name} must be a positive integer")
        if not self.camera_rows or any(type(n) is not int or not 1 <= n <= self.width for n in self.camera_rows):
            raise ValueError("camera_rows must give a positive number of cameras per row")
        if any(h < 1 for h in self.row_heights):
            raise ValueError("FastWAM image is too small for camera_rows")
        if self.video_tokens > 256 or self.horizon > 256 or max(self.padded_size) > 1024:
            raise ValueError("FastWAM supports up to 256 patches, 1024 pixels per axis and 256 action rows")
        if self.text_length > 128 or self.action_dim > 1024 or self.state_dim > 4096:
            raise ValueError("Unsupported FastWAM text, action or state width")
        if (self.steps > 16 or type(self.shift) not in (int, float) or
                not math.isfinite(self.shift) or self.shift <= 0):
            raise ValueError("FastWAM requires 1..16 steps and a positive finite shift")
        if self.normalization not in ("min/max", "z-score"):
            raise ValueError("FastWAM normalization must be min/max or z-score")
        if self.gripper_index is not None and (
            type(self.gripper_index) is not int or not 0 <= self.gripper_index < self.action_dim
        ):
            raise ValueError("gripper_index must select an action channel")

    @property
    def cameras(self) -> int:
        return sum(self.camera_rows)

    @property
    def row_heights(self) -> tuple[int, ...]:
        # Keep the same aspect ratio per view. Cumulative edges preserve
        # all pixels for odd dimensions and non-uniform camera grids.
        units = [1 / n for n in self.camera_rows]
        scale = self.height / sum(units)
        edges = [0, *(round(scale * edge) for edge in accumulate(units))]
        return tuple(b - a for a, b in zip(edges, edges[1:]))

    @property
    def padded_size(self) -> tuple[int, int]:
        # Wan2.2 reduces the first frame by 16, then the DiT uses 2x2 patches.
        return align(self.height, 32), align(self.width, 32)

    @property
    def patch_grid(self) -> tuple[int, int]:
        h, w = self.padded_size
        return h // 32, w // 32

    @property
    def video_tokens(self) -> int:
        return math.prod(self.patch_grid)

    @property
    def context_length(self) -> int:
        return self.text_length + 1

    @property
    def action_pitch(self) -> int:
        return align(self.action_dim, 8 * 16)

    @property
    def graph_shape(self) -> tuple[int, ...]:
        return (self.height, self.width, *self.padded_size, self.video_tokens, self.context_length,
                self.horizon, self.action_dim, self.state_dim, self.steps, *self.camera_rows)

    def layer_ranges(self, layers: int, video: bool, *, wide: bool = False) -> tuple[tuple[int, int], ...]:
        # A 1 MiB KD / 4 MiB instruction segment covers five video blocks
        # (including context K/V) or ten action blocks with one query tile.
        # Larger projections and short cross-attention windows need extra
        # launches. Shrink the group while keeping the same layer ordering.
        rows = self.video_tokens if video else self.horizon
        window = min(128, self.context_length)
        if rows > window and window >= 16:
            window -= window % 16
        tiles = (rows + window - 1) // window
        # The large queue holds a full untiled pass. Keep the smaller
        # groups when activation storage or additional launches dominate.
        group = layers if wide and rows <= 128 and tiles == 1 else max(1, (10 if video else 20) // (1 + tiles))
        return tuple((i, min(i + group, layers)) for i in range(0, layers, group))


def cache_shape(tokens: int) -> tuple[int, ...]:
    return 1, align(tokens) // 16, 3, 8, 8, 16, 16

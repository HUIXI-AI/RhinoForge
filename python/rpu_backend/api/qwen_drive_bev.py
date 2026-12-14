"""Native bilinear feature sampling for the released BEV deformable attention."""
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode


class _BEVUpsample(torch.nn.Module):
    """Non-overlapping 2x2 transposed convolution as one projection per input pixel."""

    def __init__(self, layer):
        super().__init__()
        from .qwen_drive_planner import _PlannerLinear

        if (layer.kernel_size != (2, 2) or layer.stride != (2, 2)
                or layer.padding != (0, 0) or layer.output_padding != (0, 0)
                or layer.dilation != (1, 1) or layer.groups != 1):
            raise ValueError("RPU BEV upsampling requires non-overlapping 2x2 filters")
        # Flatten [dy, dx, out] so a reshape and transpose restore the spatial grid.
        projection = torch.nn.Linear(layer.in_channels, 4 * layer.out_channels, bias=False, device="meta")
        projection.weight = torch.nn.Parameter(
            layer.weight.detach().permute(2, 3, 1, 0).reshape(4 * layer.out_channels, layer.in_channels),
            requires_grad=False,
        )
        self.projection = _PlannerLinear(projection)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())

    def forward(self, features):
        batch, _, height, width = features.shape
        with torch._C._DisableTorchDispatch():
            pixels = self.projection(features.permute(0, 2, 3, 1).contiguous())
        grid = pixels.view(batch, height, width, 2, 2, -1).transpose(2, 3)
        output = grid.reshape(batch, 2 * height, 2 * width, -1)
        if self.bias is not None:
            output.add_(self.bias)
        return output.permute(0, 3, 1, 2)


def prepare_bev_upsampling(bev):
    for stage in bev.adaptor.stages:
        for index, layer in enumerate(stage):
            if isinstance(layer, torch.nn.ConvTranspose2d):
                stage[index] = _BEVUpsample(layer)


def _bilinear_neighbors(grid, height, width):
    positions = (grid + 1) * grid.new_tensor((width / 2, height / 2)) - 0.5
    origin = positions.floor()
    dx, dy = (positions - origin).unbind(-1)
    x, y = origin.unbind(-1)
    left, right = (x >= 0) & (x < width), (x >= -1) & (x < width - 1)
    top, bottom = (y >= 0) & (y < height), (y >= -1) & (y < height - 1)
    valid = torch.stack((left & top, right & top, left & bottom, right & bottom), -1)
    weights = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), -1)
    base = (y * width + x).int()
    indices = torch.stack((base, base + 1, base + width, base + width + 1), -1)
    return indices.masked_fill_(~valid, 0), weights.masked_fill_(~valid, 0)


def _sample_grid(features, grid):
    batch, channels, height, width = features.shape
    grid_height, grid_width = grid.shape[1:3]
    views = features.flatten(2).transpose(1, 2).contiguous()
    results = []
    for view, locations in zip(views.split(8), grid.flatten(1, 2).split(8)):
        values = view.to(device="rpu", dtype=torch.float16)
        sampled_tiles = []
        for tile in locations.split(2048, dim=1):
            indices, coefficients = _bilinear_neighbors(tile, height, width)
            padding = -tile.shape[1] % 4
            indices = F.pad(indices, (0, 0, 0, padding)).flatten(1).contiguous()
            coefficients = F.pad(coefficients, (0, 0, 0, padding)).flatten(1).contiguous()
            sampled = torch.ops.rpu.qwen_drive_bilinear_sample(
                values, indices, coefficients.to(device="rpu", dtype=torch.float16),
            )
            sampled_tiles.append(sampled.cpu().float()[:, :tile.shape[1]])
        results.append(torch.cat(sampled_tiles, dim=1))
    return torch.cat(results).transpose(1, 2).reshape(batch, channels, grid_height, grid_width)


class BEVSamplingOnRPU(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.grid_sampler.default, torch.ops.aten.grid_sampler_2d.default):
            features, grid, interpolation, padding, align_corners = args
            if (features.dim() == 4 and interpolation == 0 and padding == 0 and not align_corners
                    and features.shape[0] % 8 == 0 and features.shape[1] == 32
                    and 0 < features.shape[2] * features.shape[3] <= 65536
                    and grid.shape[1] and grid.shape[2]):
                return _sample_grid(features, grid)
        return func(*args, **(kwargs or {}))


class BEVConv3dOnRPU(torch.nn.Module):
    def __init__(self, convolution):
        super().__init__()
        self.kernel = convolution.kernel_size
        self.padding = convolution.padding
        self.stride = convolution.stride
        self.output_channels = convolution.out_channels
        if (convolution.groups != 1 or convolution.in_channels % 16
                or convolution.dilation != (1, 1, 1) or self.stride[0] != 1
                or self.kernel not in {(1, 1, 1), (3, 3, 3)}):
            raise ValueError("RPU BEV received an unsupported 3D convolution")

        # Adjacent depth planes become extra channels of the native 2D kernel.
        padded_channels = -self.output_channels % 256
        weight = convolution.weight.detach().permute(0, 3, 4, 2, 1).flatten(3)
        weight = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, padded_channels)).contiguous()
        bias = convolution.bias
        if bias is not None:
            bias = F.pad(bias.detach(), (0, padded_channels)).to(device="rpu", dtype=torch.float16)
        self.register_buffer("weight", weight.to(device="rpu", dtype=torch.float16))
        self.register_buffer("bias", bias)

    def forward(self, volume):
        if volume.shape[0] != 1 or volume.shape[2] != 16:
            raise ValueError("RPU BEV convolutions require batch 1 and 16 depth planes")
        # The native tiled operator retains filter bytes across equal-shaped calls.
        torch.ops.rpu.release_conv2d_spm_cache()
        kernel_z, kernel_h, kernel_w = self.kernel
        pad_z, pad_h, pad_w = self.padding
        _, stride_h, stride_w = self.stride
        input_h, input_w = volume.shape[-2:]
        height = (input_h + 2 * pad_h - kernel_h) // stride_h + 1
        width = (input_w + 2 * pad_w - kernel_w) // stride_w + 1
        tile_h, tile_w = min(height, 16), min(width, 32)
        # Cover the reduced square grids without padding the last tile.
        if height == width and height in (25, 50, 100):
            tile_h, tile_w = 25, 25
        padded_h, padded_w = height + (-height % tile_h), width + (-width % tile_w)
        required_h = (padded_h - 1) * stride_h + kernel_h
        required_w = (padded_w - 1) * stride_w + kernel_w
        planes = volume[0].permute(1, 2, 3, 0).contiguous().half()
        padded = F.pad(planes, (0, 0, pad_w, required_w - input_w - pad_w,
                                pad_h, required_h - input_h - pad_h, pad_z, pad_z))
        windows = padded.unfold(0, kernel_z, 1).transpose(-2, -1)
        output = volume.new_empty((1, self.output_channels, 16, padded_h, padded_w))
        for z in range(0, 16, 8):
            for y in range(0, padded_h, tile_h):
                for x in range(0, padded_w, tile_w):
                    y0, x0 = y * stride_h, x * stride_w
                    y1, x1 = y0 + (tile_h - 1) * stride_h + kernel_h, x0 + (tile_w - 1) * stride_w + kernel_w
                    patch = windows[z:z + 8, y0:y1, x0:x1].contiguous().flatten(3).to("rpu")
                    # The sampling mode must not route eager convolutions through the FakeTensor shim.
                    with torch._C._DisableTorchDispatch():
                        tile = torch.ops.rpu.conv2d_mc_nhwc(
                            patch, self.weight, self.bias, [stride_h, stride_w], [0, 0], [1, 1], 8,
                        ).cpu()
                    output[0, :, z:z + 8, y:y + tile_h, x:x + tile_w].copy_(
                        tile[..., :self.output_channels].permute(3, 0, 1, 2),
                    )
        return output[..., :height, :width].contiguous()


def prepare_bev_convolutions(bev):
    for name, module in list(bev.named_modules()):
        if isinstance(module, torch.nn.Conv3d):
            path, _, child = name.rpartition(".")
            setattr(bev.get_submodule(path), child, BEVConv3dOnRPU(module))

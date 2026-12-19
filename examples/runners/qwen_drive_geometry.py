"""Prepare the seven additional inputs of the 200x200 eight-camera REF per calibration."""
from copy import copy

import torch
from torch.nn import functional as F


INPUT_NAMES = ("vit", "llm", "voxel_points_i32", "voxel_sources_i32", "voxel_destinations_i32",
               "getitem_128_i32", "ref_xy", "visible", "camera_count")
BEV_GRID = 200
VOXEL_CAPACITY = 983040
QUERY_CAPACITY = 7501


def geometry_inputs(bev):
    # The frame token changes more frequently than the camera calibration.
    last_key, arrays = None, None

    def prepare(meta):
        nonlocal last_key, arrays
        key = (meta["dataset_type"], tuple(meta["cam_order"]), tuple(meta["img_shape"]),
               meta["lidar2img"].tobytes(), meta["lidar2ego"].tobytes())
        if key != last_key:
            arrays = tuple(t.contiguous().numpy() for t in geometry(bev, meta))
            last_key = key
        return arrays

    return prepare


def bounded(values, size, fill):
    if values.numel() > size:
        raise ValueError(f"geometry needs {values.numel()} entries, REF supports {size}")
    return F.pad(values.to(torch.int32), (0, size - values.numel()), value=fill)


@torch.no_grad()
def geometry(bev, meta):
    if (meta["dataset_type"] != "nuplan" or len(meta["cam_order"]) != 8
            or len(set(meta["cam_order"])) != 8 or meta["img_shape"] != [(512, 896)] * 8):
        raise ValueError("Expected eight nuPlan cameras at 896x512")
    for name in ("lidar2img", "lidar2ego"):
        matrix = torch.as_tensor(meta[name])
        if matrix.shape != (8, 4, 4) or not torch.isfinite(matrix).all():
            raise ValueError(f"Invalid {name} calibration")
    view = copy(bev.view_trans)
    if tuple(view.voxel_shape) != (200, 200, 16):
        raise ValueError("Expected original view transform")
    dx, dy, dz = view.voxel_size
    view.voxel_size = (dx, dy, dz)
    view.voxel_shape = (BEV_GRID, BEV_GRID, 16)
    cameras = dict(meta, lidar2img=view._format_lidar2img(meta["lidar2img"][None]))
    coords, valid = view.coord_preparing([cameras])
    if valid.numel() != 8 * 118 * 32 * 56 or not valid.any():
        raise ValueError("Unexpected or empty BEV depth grid")
    points = valid.flatten().nonzero().flatten()
    _, x, y, z = coords.reshape(-1, 4)[points].long().unbind(1)
    pixels = 32 * 56
    sources = (points // (118 * pixels)) * pixels + points % pixels
    dest = (x * BEV_GRID + y) * 16 + z

    encoder = bev.head.transformer.encoder
    refs = encoder.get_reference_points(BEV_GRID, BEV_GRID, encoder.pc_range[5] - encoder.pc_range[2],
                                        encoder.num_points_in_pillar, dim="3d", bs=1,
                                        device="cpu", dtype=torch.float32)
    xy, mask = encoder.point_sampling(refs, encoder.pc_range, [meta])
    visible = mask[:, 0].any(-1)
    counts = visible.sum(-1)
    if not visible.any():
        raise ValueError("No visible BEV queries")
    if int(counts.max()) > QUERY_CAPACITY:
        raise ValueError(f"more than {QUERY_CAPACITY} visible queries per camera")
    indices = visible.int().topk(QUERY_CAPACITY, dim=-1).indices
    valid_queries = torch.arange(QUERY_CAPACITY)[None] < counts[:, None]
    samples = xy[:, 0][torch.arange(8)[:, None], indices]
    samples[~valid_queries] = 0
    if not torch.isfinite(samples).all():
        raise ValueError("non-finite camera projections")
    # Out-of-profile depth samples select an extra zero row, never a real voxel weight.
    return (bounded(points, VOXEL_CAPACITY, 8 * 118 * pixels), bounded(sources, VOXEL_CAPACITY, 0),
            bounded(dest, VOXEL_CAPACITY, 0), indices.int(), samples,
            valid_queries[None, :, :, None].float(), visible.sum(0).clamp_min(1)[None, :, None].float())

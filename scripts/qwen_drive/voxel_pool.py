"""Voxel row layout shared by the dynamic BEV REF and its calibration inputs."""
import numpy as np


# Each successive bucket holds twice as many depth samples per voxel.
BUCKET_ROWS = (225280, 90112, 45056, 20480, 9216, 3072, 1280, 384, 192, 64, 8)
SAMPLE_SLOTS = sum(rows * (1 << level) for level, rows in enumerate(BUCKET_ROWS))
NUM_VOXELS = 200 * 200 * 16


def voxel_tables(points, sources, destinations):
    import torch

    counts = np.bincount(destinations, minlength=NUM_VOXELS)
    if counts.size != NUM_VOXELS or counts.max() > 1 << (len(BUCKET_ROWS) - 1):
        raise ValueError("Voxel mapping exceeds the dynamic BEV REF profile")
    # Geometry already runs with the inference thread pool. Keep point order within each voxel.
    destinations = np.ascontiguousarray(destinations, dtype=np.int32)
    order = torch.argsort(torch.from_numpy(destinations), stable=True).numpy()
    starts = np.cumsum(counts) - counts
    # Actual depth point 0 always comes from pixel 0. The in-range pair (0, 1) denotes padding.
    point_table = np.zeros(SAMPLE_SLOTS, np.int32)
    source_table = np.ones(SAMPLE_SLOTS, np.int32)
    empty_row = sum(BUCKET_ROWS) - 1
    voxel_rows = np.full(NUM_VOXELS, empty_row, np.int32)
    slot_offsets = np.empty(NUM_VOXELS, dtype=np.int32)
    sample_base = row_base = 0
    for level, capacity in enumerate(BUCKET_ROWS):
        width = 1 << level
        voxels = np.flatnonzero((counts > width // 2) & (counts <= width))
        usable = capacity - int(level == len(BUCKET_ROWS) - 1)
        if voxels.size > usable:
            raise ValueError(f"Dynamic BEV needs {voxels.size} voxel rows of width {width}, REF supports {usable}")
        rows = np.arange(voxels.size, dtype=np.int32)
        slot_offsets[voxels] = sample_base + rows * width - starts[voxels]
        voxel_rows[voxels] = row_base + rows
        sample_base += capacity * width
        row_base += capacity
    # Each sorted point keeps its within-voxel index in the padded REF row.
    slots = slot_offsets[destinations[order]] + np.arange(order.size, dtype=np.int32)
    point_table[slots] = points[order]
    source_table[slots] = sources[order]
    return point_table, source_table, voxel_rows

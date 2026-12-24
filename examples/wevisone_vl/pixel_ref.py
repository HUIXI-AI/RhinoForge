import argparse
from pathlib import Path

import numpy as np

from rpu_backend.adapters.wevisone_vl.pixel_ref import PixelRefs, restore_alpha

__all__ = ["PixelRefs", "restore_alpha"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--output-hw", type=int, nargs=2, required=True)
    args = parser.parse_args()
    with np.load(args.inputs) as data:
        refs = PixelRefs(args.root, hidden_size=data["obj"].shape[-1])
        try:
            np.save(args.output, refs.decode(data, args.output_hw))
        finally:
            refs.close()

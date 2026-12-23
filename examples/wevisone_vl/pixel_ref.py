import argparse
from pathlib import Path

import numpy as np

from rpu_backend.adapters.wevisone_vl.pixel_ref import PixelRefs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--output-hw", type=int, nargs=2, required=True)
    args = parser.parse_args()
    refs = PixelRefs(args.root)
    try:
        with np.load(args.inputs) as data:
            np.save(args.output, refs.decode(data, args.output_hw))
    finally:
        refs.close()

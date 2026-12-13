"""Export the VAE and action normalization coefficients into the staging directory."""

import argparse
from pathlib import Path

import torch

from fastwam.datasets.lerobot.utils.normalizer import SingleFieldLinearNormalizer, load_dataset_stats_from_json
from fastwam.models.wan22.wan_video_vae import WanVideoVAE38


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()

    stats = load_dataset_stats_from_json(str(args.stats))["action"]["default"]
    normalizer = SingleFieldLinearNormalizer({
        key.removeprefix("global_"): value
        for key, value in stats.items()
        if key.startswith("global_")
    })
    torch.save({"scale": normalizer.scale, "offset": normalizer.offset}, args.stage / "action-normalization.pt")
    vae = WanVideoVAE38()
    torch.save({"mean": vae.mean, "inv_std": vae.inv_std}, args.stage / "vae-scale.pt")


if __name__ == "__main__":
    main()

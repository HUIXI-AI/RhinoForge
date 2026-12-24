"""Package the two compiled grid programs with their checkpoint identity."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from rpu_backend.adapters.wevisone_vl.profiles import CHECKPOINTS, decoder_width


def collect(root, sidecar):
    width = decoder_width(sidecar)
    model, revision, digest = CHECKPOINTS[width]
    assets = []
    for grid in ("20x28", "28x28"):
        directory = root / grid
        info = json.loads((directory / "compile.json").read_text())
        inputs = {x["name"]: x["shape"] for x in info["inputs"]}
        if (inputs["obj"] != [1, width] or inputs["vit_5"][-2:] != list(map(int, grid.split("x")))
                or hashlib.sha256((directory / "model.ref").read_bytes()).hexdigest() != info["ref_sha256"]):
            raise ValueError(f"Compiled REF does not match {model}, grid {grid}")
        assets.extend(directory / name for name in ("model.ref", "model.json", "compile.json"))
    return dict(model=model, revision=revision, sidecar_sha256=digest), assets


def package(root, sidecar, output, engine_dir=None, also=None):
    info, files = collect(root, sidecar)
    prefix = info["model"].split("/")[-1] + "-pixel-refs"
    assets = [(file, file.relative_to(root)) for file in files]
    if also:
        other, extra = collect(*also)
        if info["model"] == other["model"]:
            raise ValueError("Combined package requires distinct 2B and 4B checkpoints")
        prefix = "WeVisOne-VL-r1-extension"
        models = {}
        assets = []
        for profile, directory, items in ((info, root, files), (other, also[0], extra)):
            name = profile["model"].split("-")[-1]
            models[name] = profile
            assets.extend((file, Path(name) / file.relative_to(directory)) for file in items)
        info = {"models": models}
    engine_files = [] if engine_dir is None else [
        engine_dir / name for name in ("py_rrt_engine.cpython-312-aarch64-linux-gnu.so", "librhinort.so")
    ]
    engine_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in engine_files}
    info.update(runtime="Launch 1.2.0; py_rrt_engine on R1", engine_sha256=engine_hashes)
    metadata = json.dumps(info, indent=2).encode()
    with tarfile.open(output, "x:gz") as archive:
        entry = tarfile.TarInfo(prefix + "/manifest.json")
        entry.size = len(metadata)
        archive.addfile(entry, io.BytesIO(metadata))
        for file in engine_files:
            archive.add(file, arcname=f"{prefix}/engine/{file.name}")
        for asset, relative in assets:
            archive.add(asset, arcname=f"{prefix}/{relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "sidecar", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--engine-dir", type=Path)
    parser.add_argument("--also", type=Path, nargs=2, metavar=("ROOT", "SIDECAR"))
    package(**vars(parser.parse_args()))

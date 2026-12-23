"""Package the two compiled grid programs with their checkpoint identity."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from rpu_backend.adapters.wevisone_vl.profiles import CHECKPOINTS


def package(root, sidecar, output, engine_dir=None):
    digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    for width, (model, revision, expected) in CHECKPOINTS.items():
        if digest == expected:
            break
    else:
        raise ValueError("Unknown pixel decoder checkpoint")
    assets = []
    for grid in ("20x28", "28x28"):
        directory = root / grid
        info = json.loads((directory / "compile.json").read_text())
        inputs = {x["name"]: x["shape"] for x in info["inputs"]}
        if (inputs["obj"] != [1, width] or inputs["vit_5"][-2:] != list(map(int, grid.split("x")))
                or hashlib.sha256((directory / "model.ref").read_bytes()).hexdigest() != info["ref_sha256"]):
            raise ValueError(f"Compiled REF does not match {model}, grid {grid}")
        assets.extend(directory / name for name in ("model.ref", "model.json", "compile.json"))
    engine_files = [] if engine_dir is None else [
        engine_dir / name for name in ("py_rrt_engine.cpython-312-aarch64-linux-gnu.so", "librhinort.so")
    ]
    engine_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in engine_files}
    metadata = json.dumps(dict(model=model, revision=revision, sidecar_sha256=digest,
                               runtime="Launch 1.2.0; py_rrt_engine on R1", engine_sha256=engine_hashes), indent=2).encode()
    prefix = model.split("/")[-1] + "-pixel-refs"
    with tarfile.open(output, "x:gz") as archive:
        entry = tarfile.TarInfo(prefix + "/manifest.json")
        entry.size = len(metadata)
        archive.addfile(entry, io.BytesIO(metadata))
        for file in engine_files:
            archive.add(file, arcname=f"{prefix}/engine/{file.name}")
        for asset in assets:
            archive.add(asset, arcname=f"{prefix}/{asset.relative_to(root)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "sidecar", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--engine-dir", type=Path)
    package(**vars(parser.parse_args()))

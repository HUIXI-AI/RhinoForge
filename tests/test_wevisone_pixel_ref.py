import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.wevisone_vl.pixel_ref import PixelRefs


def test_grid_routing_and_output_resize(tmp_path, monkeypatch):
    opened, closed = [], []
    native = np.linspace(0, 1, 1024**2, dtype=np.float32).reshape(1, 1, 1024, 1024)

    class Engine:
        def init(self, path, config):
            opened.append(path)
            return True

        def process(self, arrays):
            assert len(arrays) == 7 and all(a.flags.c_contiguous for a in arrays)
            return 0

        def get_output(self, index):
            return native

        def cleanup(self):
            closed.append(self)

    monkeypatch.setitem(sys.modules, "py_rrt_engine", SimpleNamespace(RhinoInferenceEngine=Engine))
    refs = PixelRefs(tmp_path)
    for h in (20, 28):
        grid = tmp_path / f"{h}x28"
        grid.mkdir()
        inputs = {"rgb": np.zeros((1, 3, 1024, 1024), np.float32),
                  **{f"vit_{i}": np.zeros((1, 1024, h, 28), np.float32) for i in (5, 11, 17, 23)},
                  "obj": np.zeros((1, 2048), np.float32), "box": np.zeros((1, 4), np.float32)}
        manifest = [{"name": k, "shape": v.shape, "dtype": "float32"} for k, v in inputs.items()]
        (grid / "compile.json").write_text(json.dumps({"inputs": manifest}))
        for size in [(320, 448), (481, 639)]:
            output = refs.decode(inputs, size)
            expected = torch.nn.functional.interpolate(torch.from_numpy(native), size=size,
                                                       mode="bilinear", align_corners=False)
            np.testing.assert_array_equal(output, expected.numpy())
        assert opened[-1] == str(grid / "model.ref")
    with pytest.raises(ValueError, match="vit_11"):
        refs.decode({**inputs, "vit_11": inputs["vit_11"][:, :, :20]}, (320, 448))
    refs.close()
    assert len(opened) == len(closed) == 2


def test_4b_package_rejects_2b_identity_and_features(tmp_path):
    from rpu_backend.adapters.wevisone_vl.profiles import CHECKPOINTS

    manifest = tmp_path / "manifest.json"
    for width in (2048, 2560):
        model, revision, sidecar = CHECKPOINTS[width]
        manifest.write_text(json.dumps(dict(model=model, revision=revision, sidecar_sha256=sidecar)))
        if width == 2048:
            with pytest.raises(ValueError, match="checkpoint"):
                PixelRefs(tmp_path, hidden_size=2560)
    refs = PixelRefs(tmp_path, hidden_size=2560)
    inputs = {"rgb": np.empty((1, 3, 1024, 1024), np.float32),
              **{f"vit_{i}": np.empty((1, 1024, 20, 28), np.float32) for i in (5, 11, 17, 23)},
              "obj": np.empty((1, 2048), np.float32), "box": np.empty((1, 4), np.float32)}
    with pytest.raises(ValueError, match="obj requires"):
        refs.decode(inputs, (320, 448))
    assert not refs.engines


def test_combined_package_selects_checkpoint_and_preserves_legacy(tmp_path, monkeypatch):
    import hashlib
    import tarfile

    from examples.wevisone_vl.package_refs import package
    from rpu_backend.adapters.wevisone_vl.profiles import CHECKPOINTS

    sources = []
    for width, (model, revision, _) in CHECKPOINTS.items():
        root = tmp_path / str(width)
        root.mkdir()
        sidecar = root / "mask_decoder.pt"
        sidecar.write_bytes(model.encode())
        digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        monkeypatch.setitem(CHECKPOINTS, width, (model, revision, digest))
        for h in (20, 28):
            grid = root / f"{h}x28"
            grid.mkdir()
            (grid / "model.ref").write_bytes(model.encode())
            (grid / "model.json").write_text("{}")
            inputs = [{"name": "obj", "shape": [1, width]},
                      {"name": "vit_5", "shape": [1, 1024, h, 28]}]
            (grid / "compile.json").write_text(json.dumps({"inputs": inputs, "ref_sha256": digest}))
        sources.append((root, sidecar))

    output = tmp_path / "combined.tar.gz"
    with pytest.raises(ValueError, match="distinct"):
        package(*sources[0], output, also=sources[0])
    package(*sources[1], output, also=sources[0])
    with tarfile.open(output) as archive:
        archive.extractall(tmp_path, filter="data")
    combined = tmp_path / "WeVisOne-VL-r1-extension"
    for width, size in ((2048, "2B"), (2560, "4B")):
        refs = PixelRefs(combined, hidden_size=width)
        assert refs.root == combined / size
        for grid in ("20x28", "28x28"):
            assert (refs.root / grid / "model.ref").read_text() == CHECKPOINTS[width][0]
    manifest = combined / "manifest.json"
    info = json.loads(manifest.read_text())
    info["models"]["4B"] = info["models"]["2B"]
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="checkpoint"):
        PixelRefs(combined, hidden_size=2560)

    legacy = tmp_path / "single.tar.gz"
    package(*sources[1], legacy)
    with tarfile.open(legacy) as archive:
        archive.extractall(tmp_path, filter="data")
    assert PixelRefs(tmp_path / "WeVisOne-VL-4B-pixel-refs", hidden_size=2560).packaged

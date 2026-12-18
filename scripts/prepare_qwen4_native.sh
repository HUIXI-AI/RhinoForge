#!/usr/bin/env bash
# Stage the matching Graph/Launch ABI without changing the default RhinoForge build.
set -euo pipefail
backend=${1:?pass the rpu_backend repository}
launch=${2:?pass the rhino-launch-kernel repository}
dest=${3:?pass a new staging directory}
rev=f65d1ed859b958a77d01db7ab1e87b61b06eb845
launch_rev=$(git -C "$backend" rev-parse "$rev:third_party/rhino-launch-kernel")
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$dest"
git -C "$backend" archive "$rev" CMakeLists.txt src release.toml 'tests/*.cpp' | tar -x -C "$dest"
mkdir -p "$dest/third_party/rhino-launch-kernel"
git -C "$launch" archive "$launch_rev" | tar -x -C "$dest/third_party/rhino-launch-kernel"
cp "$root"/src/ops/qwen4_* "$dest/src/ops/"
cp "$root"/src/core/qwen4_graph_programs.inc "$dest/src/core/"
(cd "$dest/src" && echo 'b3bd4073d674b22ab496ec7785876046b847a369fe8602cdae190a13b7fd9cb6  rhinoOpLib_current.ref' | sha256sum -c -)

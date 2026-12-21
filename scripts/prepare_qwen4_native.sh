#!/usr/bin/env bash
# Stage the matching Graph/Launch ABI without changing the default RhinoForge build.
set -euo pipefail
backend=${1:?pass the rpu_backend repository}
launch=${2:?pass the rhino-launch-kernel repository}
dest=${3:?pass a new staging directory}
rev=484f5769551cd8783b15f20211e84ee948da1083
launch_rev=$(git -C "$backend" rev-parse "$rev:third_party/rhino-launch-kernel")
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$dest"
git -C "$backend" archive "$rev" CMakeLists.txt src release.toml 'tests/*.cpp' | tar -x -C "$dest"
mkdir -p "$dest/third_party/rhino-launch-kernel"
git -C "$launch" archive "$launch_rev" | tar -x -C "$dest/third_party/rhino-launch-kernel"
cp "$root"/src/ops/qwen4_* "$dest/src/ops/"
cp "$root"/src/core/qwen4_graph_programs.inc "$dest/src/core/"
(cd "$dest/src" && echo '91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096  rhinoOpLib_current.ref' | sha256sum -c -)

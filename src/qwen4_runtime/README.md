# Qwen4 R45 native build profile

This directory contains Qwen4-only host code and the Launch 1.3/operator-ABI-3
tables. Common runtime, Graph and operator implementations live in the existing
`src/core`, `src/graph` and `src/ops` directories. Their version-dependent paths
are selected at compile time by `RHINOFORGE_QWEN4_RUNTIME`, defined only on this
target. The default target retains the Launch 1.2/operator-ABI-1 paths.

Enable this profile with `-DRHINOFORGE_BUILD_QWEN4=ON` in a separate build directory.
Use the matching SDK package described in [the Qwen4 example](../../examples/internal/qwen4/README.md).

`sources.json` lists every compilation unit and local include. CMake compiles
the mapped sources directly, without copying a second source tree. Only three
same-name headers remain versioned here: `rpu_graph_program_contracts.h`,
`rpu_grouped_linear_tiling.h` and `rpu_linear_tiling.h`. They describe different
operator layouts and tiling policies; the shared headers select them only for
Qwen4. All other files here have no counterpart in the default source tree.
The build does not download sources, use a submodule, or inspect a private
repository. Keep this profile's source list and dependencies separate from the
default target.

The host implementations originate from rpu_backend commit
`484f5769551cd8783b15f20211e84ee948da1083`. The public profile retains the Qwen4
and generic tensor/runtime surfaces, omits other fused model targets, uses the
public operator sidecar reader instead of payload-format discovery, and binds
only the certified R45 asset. The compiled host tiling tables are part of the
matching operator dispatch policy; they contain no operator executable payload.

Changes to a reused public file can affect both profiles. Run the affected host
checks and build both profiles; device changes also require the relevant smoke
checks. Runtime packages, generated build trees and validation reports stay
outside this directory.

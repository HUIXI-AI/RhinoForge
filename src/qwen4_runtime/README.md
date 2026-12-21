# Qwen4 R45 native build profile

This directory isolates the host-side Launch 1.3/operator-ABI-3 implementation
needed by Qwen4. The default `src/CMakeLists.txt` continues to compile the existing
Launch 1.2/operator-ABI-1 source set. No default source file includes this tree.

Enable this profile with `-DRHINOFORGE_BUILD_QWEN4=ON` in a separate build directory.
Use the matching SDK package described in [the Qwen4 example](../../../examples/internal/qwen4/README.md).

`sources.json` lists every compilation unit and local include. Identical files
reuse the existing public source. ABI-dependent implementations remain here to
avoid changing layouts, Graph lifecycle or launch parameters for other models.
CMake assembles only that manifest into its build tree, preserving local include
resolution. It does not download sources, use a submodule, or inspect a private
repository. Do not merge this profile's source list into the default target.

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

cmake_minimum_required(VERSION 3.19)
include(release/version.cmake)
project(RhinoForge VERSION ${RHINOFORGE_CMAKE_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# The wheel/runtime loads Launch and PyTorch through the deployment
# environment.  Never bake a build-machine RUNPATH into the publishable
# extension (it can disclose internal paths and can silently select the wrong
# runtime set).  Validation builds may still provide LD_LIBRARY_PATH.
set(CMAKE_SKIP_RPATH ON)

# Strip absolute build-tree paths from __FILE__/__builtin_FILE (assert/TORCH_CHECK
# messages) so the shipped .so does not leak the build machine's source layout.
add_compile_options(
    "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
    "-fmacro-prefix-map=${CMAKE_SOURCE_DIR}=.")

# === Python3 ===
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# === PyTorch: auto-detect from current Python environment ===
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX} ${CMAKE_PREFIX_PATH})
find_package(Torch REQUIRED)
add_subdirectory(src)

install(TARGETS rpu_backend LIBRARY DESTINATION rpu_backend)

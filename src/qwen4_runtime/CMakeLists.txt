# Explicit opt-in: this target never enters the default backend.
find_package(rhino_launch 1.3.0 EXACT CONFIG REQUIRED)
if(NOT RHINO_LAUNCH_RELEASE_VERSION STREQUAL "1.3.0" OR
   NOT RHINO_LAUNCH_ABI_VERSION STREQUAL "1")
    message(FATAL_ERROR "Qwen4 requires the matching Launch 1.3.0 / ABI 1 SDK")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(qwen4_lock "${CMAKE_SOURCE_DIR}/release/qwen4-runtime-dependencies.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${qwen4_lock}")
file(READ "${qwen4_lock}" qwen4_dependencies)
get_filename_component(qwen4_sdk "${rhino_launch_DIR}/../../.." REALPATH)
string(JSON expected_launch GET "${qwen4_dependencies}" launch_kernel sha256)
string(JSON expected_ops GET "${qwen4_dependencies}" artifacts rhino_ops_main sha256)
string(JSON expected_sidecar GET "${qwen4_dependencies}" artifacts rhino_ops_main sidecar_sha256)
file(SHA256 "${qwen4_sdk}/lib/librhino_launch.so.1.3.0" actual_launch)
file(SHA256 "${qwen4_sdk}/ops/rhinoOpLib_current.ref" actual_ops)
file(SHA256 "${qwen4_sdk}/ops/rhinoOpLib_current.ref.kernels" actual_sidecar)
if(NOT actual_launch STREQUAL expected_launch OR NOT actual_ops STREQUAL expected_ops OR
   NOT actual_sidecar STREQUAL expected_sidecar)
    message(FATAL_ERROR "Qwen4 SDK components do not match qwen4-runtime-dependencies.json")
endif()
string(JSON RHINOFORGE_RUNTIME_DEPENDENCIES SET "${qwen4_dependencies}"
    artifacts rhino_ops_expansion "{\"sha256\":\"\"}")
rhinoforge_generate_runtime_identity("${CMAKE_CURRENT_BINARY_DIR}/generated")
file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/generated/rhino_runtime_identity.h"
    "inline constexpr auto& kKvInsertCostOplibSha256 = kKvInsertCostOperatorSha256;\n"
    "inline constexpr char kKvInsertCostOplibSidecarSha256[] = \"${expected_sidecar}\";\n")

# Same-named headers from different ABIs must resolve within one coherent tree.
set(qwen4_tree "${CMAKE_CURRENT_BINARY_DIR}/source")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/sources.json")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/sources.json" manifest)
string(JSON file_count LENGTH "${manifest}" files)
math(EXPR last_file "${file_count} - 1")
foreach(index RANGE ${last_file})
    string(JSON destination MEMBER "${manifest}" files ${index})
    string(JSON source GET "${manifest}" files "${destination}")
    get_filename_component(directory "${qwen4_tree}/${destination}" DIRECTORY)
    file(MAKE_DIRECTORY "${directory}")
    configure_file("${CMAKE_SOURCE_DIR}/src/${source}" "${qwen4_tree}/${destination}" COPYONLY)
endforeach()
string(JSON source_count LENGTH "${manifest}" sources)
math(EXPR last_source "${source_count} - 1")
set(qwen4_sources)
foreach(index RANGE ${last_source})
    string(JSON source GET "${manifest}" sources ${index})
    list(APPEND qwen4_sources "${qwen4_tree}/${source}")
endforeach()

add_library(rpu_backend SHARED ${qwen4_sources})
target_compile_definitions(rpu_backend PRIVATE RPU_PUBLIC_RELEASE_BUILD=1)
target_include_directories(rpu_backend PRIVATE
    ${TORCH_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS}
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${qwen4_tree}" "${qwen4_tree}/core" "${qwen4_tree}/ops"
    "${qwen4_tree}/graph" "${qwen4_tree}/fused")
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import pathlib,torch; print(pathlib.Path(torch.__file__).parent / 'lib')"
    OUTPUT_VARIABLE qwen4_torch_lib OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
find_library(qwen4_torch_python NAMES torch_python PATHS "${qwen4_torch_lib}" NO_DEFAULT_PATH REQUIRED)
target_link_libraries(rpu_backend PRIVATE
    ${TORCH_LIBRARIES} ${qwen4_torch_python} Python3::Python
    rhino_launch::rhino_launch OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} rpu_api Hxil)
target_link_options(rpu_backend PRIVATE "-Wl,--no-undefined")
target_compile_options(rpu_backend PRIVATE
    "-ffile-prefix-map=${qwen4_tree}=src"
    "-fmacro-prefix-map=${qwen4_tree}=src"
    "-ffile-prefix-map=${qwen4_torch_lib}/..=torch"
    "-fmacro-prefix-map=${qwen4_torch_lib}/..=torch")
set_target_properties(rpu_backend PROPERTIES PREFIX "" SUFFIX ".so"
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/rpu_backend")

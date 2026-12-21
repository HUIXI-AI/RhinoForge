# Qwen4 delivery branch: one Launch 1.3 / R45 target.
find_package(rhino_launch 1.3.0 EXACT CONFIG REQUIRED)
if(NOT RHINO_LAUNCH_RELEASE_VERSION STREQUAL "1.3.0" OR
   NOT RHINO_LAUNCH_ABI_VERSION STREQUAL "1")
    message(FATAL_ERROR "Qwen4 requires the matching Launch 1.3.0 / ABI 1 SDK")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(qwen4_lock "${CMAKE_SOURCE_DIR}/release/runtime-dependencies.json")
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
    message(FATAL_ERROR "Qwen4 SDK components do not match runtime-dependencies.json")
endif()
rhinoforge_generate_runtime_identity("${CMAKE_CURRENT_BINARY_DIR}/generated")

set(qwen4_sources
    "core/fused_model_base.cpp"
    "core/fmb_three_stage_chunk_plan.cpp"
    "core/rpu_backend.cpp"
    "core/rpu_caching_allocator.cpp"
    "core/rpu_runtime_extras.cpp"
    "core/rpu_runtime_state.cpp"
    "core/rpu_spm_allocator.cpp"
    "core/rpu_spm_pipeline.cpp"
    "graph/graph_infra.cpp"
    "graph/graph_register_census.cpp"
    "graph/graph_runtime.cpp"
    "graph/graph_runtime_capture.cpp"
    "graph/graph_runtime_child.cpp"
    "graph/graph_runtime_dump.cpp"
    "graph/graph_runtime_execute.cpp"
    "graph/graph_cpu_fallback_stub.cpp"
    "graph/graph_pybind.cpp"
    "graph/custom_cpu_fallback_dispatch.cpp"
    "graph/graph_spm_reset_guard.cpp"
    "graph/graph_async_end.cpp"
    "ops/rpu_argmax.cpp"
    "ops/rpu_bmm.cpp"
    "ops/rpu_cast.cpp"
    "ops/rpu_concat.cpp"
    "ops/rpu_conv2d.cpp"
    "ops/rpu_eltwise_binary.cpp"
    "ops/rpu_eltwise_unary.cpp"
    "ops/rpu_embedding.cpp"
    "ops/rpu_im2col.cpp"
    "ops/rpu_layernorm.cpp"
    "ops/rpu_linear.cpp"
    "ops/rpu_linear_gemv.cpp"
    "ops/rpu_kvinsert_segment_plan.cpp"
    "ops/rpu_llama_kvcache.cpp"
    "ops/rpu_memcpy.cpp"
    "ops/rpu_moe_select.cpp"
    "ops/rpu_mrope.cpp"
    "ops/rpu_partial_mrope.cpp"
    "ops/rpu_l2norm.cpp"
    "ops/rpu_cumsum.cpp"
    "ops/rpu_unit_tril_inv.cpp"
    "ops/rpu_fla_conv1d.cpp"
    "ops/rpu_tile.cpp"
    "ops/rpu_slice.cpp"
    "ops/rpu_permute.cpp"
    "ops/rpu_gdn_recurrent.cpp"
    "ops/rpu_gather.cpp"
    "ops/rpu_grouped_parallel_linear.cpp"
    "ops/rpu_moe_gather_mul.cpp"
    "ops/rpu_moe_index_shuffle.cpp"
    "ops/rpu_moe_topk_prob_norm.cpp"
    "ops/qwen4_decode_graph.cpp"
    "ops/qwen4_gdn_cpu.cpp"
    "ops/qwen4_hc_fused.cpp"
    "ops/qwen4_grouped_experts.cpp"
    "ops/qwen4_host_projections.cpp"
    "ops/qwen4_ple_rows.cpp"
    "ops/qwen4_native_session.cpp"
    "ops/rpu_qwen3_5_gdn_fused.cpp"
    "ops/rpu_pad.cpp"
    "ops/rpu_reduce.cpp"
    "ops/rpu_rmsnorm.cpp"
    "ops/rpu_rope.cpp"
    "ops/rpu_rope_2d.cpp"
    "ops/rpu_fast_pos_embed.cpp"
    "ops/rpu_all_gather.cpp"
    "ops/rpu_sdpa.cpp"
    "ops/rpu_sdpa_dispatch.cpp"
    "ops/rpu_sdpa_vctxlen.cpp"
    "ops/rpu_scatternd_add.cpp"
    "ops/rpu_sdpa_minibatch.cpp"
    "ops/rpu_softmax.cpp"
    "ops/rpu_transpose.cpp"
    "ops/rpu_forge.cpp"
    "core/rpu_projection_kernel_policy.cpp"
)

add_library(rpu_backend SHARED ${qwen4_sources})
target_compile_definitions(rpu_backend PRIVATE
    RPU_PUBLIC_RELEASE_BUILD=1)
target_include_directories(rpu_backend PRIVATE
    ${TORCH_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS}
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/src/core"
    "${CMAKE_SOURCE_DIR}/src/ops" "${CMAKE_SOURCE_DIR}/src/graph"
    "${CMAKE_SOURCE_DIR}/src/fused")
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
    "-ffile-prefix-map=${qwen4_torch_lib}/..=torch"
    "-fmacro-prefix-map=${qwen4_torch_lib}/..=torch")
set_target_properties(rpu_backend PROPERTIES PREFIX "" SUFFIX ".so"
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/rpu_backend")

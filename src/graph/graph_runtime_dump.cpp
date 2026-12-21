// Read-only public Graph structure; no addresses, register words or payloads.
#include "graph/graph_runtime.h"
#if defined(RHINOFORGE_QWEN4_RUNTIME)

#include <algorithm>
#include <cstdio>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <iomanip>
#include <sstream>
#if defined(RHINOFORGE_QWEN4_RUNTIME)

// =============================================================================
// G4.B-5 — dump_resources(owner tree 全量渲染)
// =============================================================================
#else // RHINOFORGE_QWEN4_RUNTIME
#include <cstdio>
#include <cctype>
#endif // RHINOFORGE_QWEN4_RUNTIME

std::string RpuKernelGraph::dump_resources() const {
    std::ostringstream os;
    const size_t n_persist  = host_callback_persistent_owners_.size();
    const size_t n_zerocopy = host_callback_zero_copy_holders_.size();
    const size_t n_t3xform  = tier3_oneshot_transient_owners_.size();
    const char* st = "Unknown";
    switch (state_) {
        case State::PASSTHROUGH: st = "PASSTHROUGH"; break;
        case State::RECORDING:   st = "RECORDING";   break;
        case State::REPLAYING:   st = "REPLAYING";   break;
        case State::BUILT:       st = "BUILT";       break;
    }
    os << "GraphResources state=" << st
       << " total=" << (n_persist + n_zerocopy + n_t3xform)
       << " StableOutput=" << n_persist
       << " ZeroCopyStorageHolder=" << n_zerocopy
       << " TransientTier3Buffer=" << n_t3xform << "\n";
    auto render = [&](size_t idx, const GraphOwnedResource& r) {
        os << "  [" << std::setw(3) << std::setfill('0') << idx
           << std::setfill(' ') << "] " << resource_kind_name(r.kind)
           << " owner=" << r.owner_node_id
#if defined(RHINOFORGE_QWEN4_RUNTIME)
           << " ptr=0x" << std::hex << reinterpret_cast<uintptr_t>(r.ptr)
           << " dev=0x" << r.dev_addr << std::dec
#endif // RHINOFORGE_QWEN4_RUNTIME
           << " nbytes=" << r.nbytes
           << " state=" << lifetime_state_name(r.state);
        if (r.pool_slot_id != kInvalidPoolSlotId) {
            os << " pool_slot=" << r.pool_slot_id;
        }
        if (r.allocator_block_id != 0) {
            os << " block_id=" << r.allocator_block_id;
        }
        os << "\n";
    };
    size_t idx = 0;
    for (const auto& r : host_callback_persistent_owners_)  render(idx++, r);
    for (const auto& r : host_callback_zero_copy_holders_)  render(idx++, r);
    for (const auto& r : tier3_oneshot_transient_owners_)   render(idx++, r);
    return os.str();
}

namespace {

#if defined(RHINOFORGE_QWEN4_RUNTIME)
const char* state_name(RpuKernelGraph::State s) {
    switch (s) {
        case RpuKernelGraph::State::PASSTHROUGH: return "PASSTHROUGH";
        case RpuKernelGraph::State::RECORDING:   return "RECORDING";
        case RpuKernelGraph::State::BUILT:       return "BUILT";
        case RpuKernelGraph::State::REPLAYING:   return "REPLAYING";
#else // RHINOFORGE_QWEN4_RUNTIME
const char* graph_state_name(RpuKernelGraph::State state) {
    switch (state) {
    case RpuKernelGraph::State::PASSTHROUGH: return "PASSTHROUGH";
    case RpuKernelGraph::State::RECORDING: return "RECORDING";
    case RpuKernelGraph::State::BUILT: return "BUILT";
    case RpuKernelGraph::State::REPLAYING: return "REPLAYING";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    return "?";
#else // RHINOFORGE_QWEN4_RUNTIME
    return "UNKNOWN";
#endif // RHINOFORGE_QWEN4_RUNTIME
}

#if defined(RHINOFORGE_QWEN4_RUNTIME)
const char* node_kind_name(GraphNodeKind k) {
    switch (k) {
        case GraphNodeKind::Kernel:        return "Kernel";
        case GraphNodeKind::Memcpy:        return "Memcpy";
        case GraphNodeKind::Memset:        return "Memset";
        case GraphNodeKind::ChildGraph:    return "ChildGraph";
        case GraphNodeKind::Branch:        return "Branch";
        case GraphNodeKind::HostCallback:  return "HostCallback";
        case GraphNodeKind::Tier3Oneshot:  return "Tier3Oneshot";
        case GraphNodeKind::Dma:           return "Dma";
        case GraphNodeKind::Barrier:       return "Barrier";
#else // RHINOFORGE_QWEN4_RUNTIME
const char* graph_node_kind_name(GraphNodeKind kind) {
    switch (kind) {
    case GraphNodeKind::Kernel: return "Kernel";
    case GraphNodeKind::Memcpy: return "Memcpy";
    case GraphNodeKind::Memset: return "Memset";
    case GraphNodeKind::ChildGraph: return "ChildGraph";
    case GraphNodeKind::Branch: return "Branch";
    case GraphNodeKind::HostCallback: return "HostCallback";
    case GraphNodeKind::Tier3Oneshot: return "Tier3Oneshot";
    case GraphNodeKind::Dma: return "Dma";
    case GraphNodeKind::Barrier: return "Barrier";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    return "?";
#else // RHINOFORGE_QWEN4_RUNTIME
    return "Unknown";
#endif // RHINOFORGE_QWEN4_RUNTIME
}

#if defined(RHINOFORGE_QWEN4_RUNTIME)
const char* copy_kind_name(CopyKind k) {
    switch (k) {
        case CopyKind::HOST_MEMCPY: return "host_memcpy";
        case CopyKind::DDR_TO_DDR:  return "ddr_to_ddr";
        case CopyKind::DDR_TO_SPM:  return "ddr_to_spm";
        case CopyKind::SPM_TO_DDR:  return "spm_to_ddr";
        case CopyKind::SPM_TO_SPM:  return "spm_to_spm";
    }
    return "?";
}

std::string format_hex(uint64_t v) {
    std::ostringstream o;
    o << "0x" << std::hex << v;
    return o.str();
}

std::string format_cores(const std::vector<uint8_t>& cores) {
    if (cores.empty()) return "[]";
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < cores.size(); ++i) {
        if (i) o << ",";
        o << static_cast<int>(cores[i]);
    }
    o << "]";
    return o.str();
}

std::string format_grid(const std::vector<uint16_t>& dims) {
    if (dims.empty()) return "[]";
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) o << ",";
        o << dims[i];
    }
    o << "]";
    return o.str();
}

// 给定节点下标 idx,反查它在 segments_ 中归属的 segment id;非 Kernel 节点返回 -1。
int64_t segment_id_of(const std::vector<Segment>& segs, size_t idx) {
    for (size_t s = 0; s < segs.size(); ++s) {
        if (idx >= segs[s].start_idx && idx < segs[s].end_idx) {
            return static_cast<int64_t>(s);
        }
    }
    return -1;
}

// kernel 名称:enum 路径走 KERNEL_ID_NAMES,dynamic 路径走 kernel_name 字段。
std::string kernel_node_name(const KernelNodeData& k) {
    if (k.kernel_id.has_value()) {
        size_t idx = static_cast<size_t>(*k.kernel_id);
        if (idx < static_cast<size_t>(KernelId::_COUNT)) {
            return KERNEL_ID_NAMES[idx];
        }
        return "kernel_id#" + std::to_string(idx);
    }
    if (!k.kernel_name.empty()) return k.kernel_name;
    return "<unnamed>";
}

const char* ddr_register_role_name(GraphDdrRegisterRole role) {
    switch (role) {
    case GraphDdrRegisterRole::ModelWeight: return "model_weight";
    case GraphDdrRegisterRole::KeyCache: return "key_cache";
    case GraphDdrRegisterRole::ValueCache: return "value_cache";
    case GraphDdrRegisterRole::SemanticInput: return "semantic_input";
    case GraphDdrRegisterRole::Int8ModelWeight: return "int8_model_weight";
    case GraphDdrRegisterRole::PackedFp4ModelWeight: return "packed_fp4_model_weight";
    case GraphDdrRegisterRole::Fp8BlockScale: return "fp8_block_scale";
    case GraphDdrRegisterRole::PackedInt4ModelWeight: return "packed_int4_model_weight";
    case GraphDdrRegisterRole::PerChannelScale: return "per_channel_scale";
    case GraphDdrRegisterRole::Fp32PerChannelScale: return "fp32_per_channel_scale";
    case GraphDdrRegisterRole::Fp8ModelWeight: return "fp8_model_weight";
    case GraphDdrRegisterRole::PackedUint4ModelWeight: return "packed_uint4_model_weight";
    case GraphDdrRegisterRole::PerGroupScale: return "per_group_scale";
    case GraphDdrRegisterRole::NegativeZeroPoint: return "negative_zero_point";
#else // RHINOFORGE_QWEN4_RUNTIME
const char* copy_kind_name(CopyKind kind) {
    switch (kind) {
    case CopyKind::HOST_MEMCPY: return "host";
    case CopyKind::DDR_TO_DDR: return "ddr_to_ddr";
    case CopyKind::DDR_TO_SPM: return "ddr_to_spm";
    case CopyKind::SPM_TO_DDR: return "spm_to_ddr";
    case CopyKind::SPM_TO_SPM: return "spm_to_spm";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
    return "unknown";
}

#if defined(RHINOFORGE_QWEN4_RUNTIME)
const char* ddr_register_dtype_name(at::ScalarType dtype) {
    switch (dtype) {
    case at::kFloat: return "fp32";
    case at::kHalf: return "fp16";
    case at::kChar: return "int8";
    case at::kByte: return "uint8";
    case at::kShort: return "int16";
    case at::kInt: return "int32";
    default: return "other";
#else // RHINOFORGE_QWEN4_RUNTIME
const char* dma_variant_name(DmaNodeData::Variant variant) {
    switch (variant) {
    case DmaNodeData::Variant::Fixed: return "fixed";
    case DmaNodeData::Variant::MutableSrc: return "mutable_src";
    case DmaNodeData::Variant::MutableDst: return "mutable_dst";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if !defined(RHINOFORGE_QWEN4_RUNTIME)
    return "unknown";
}

template <typename T>
void append_values(std::ostringstream& out, const std::vector<T>& values) {
    out << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ",";
        out << static_cast<uint64_t>(values[i]);
    }
    out << "]";
}

std::string graph_kernel_name(const KernelNodeData& kernel) {
    if (kernel.kernel_id.has_value()) {
        const size_t id = static_cast<size_t>(*kernel.kernel_id);
        if (id < static_cast<size_t>(KernelId::_COUNT)) {
            return KERNEL_ID_NAMES[id];
        }
        return "kernel_id#" + std::to_string(id);
    }
    return kernel.kernel_name.empty() ? "<unnamed>" : kernel.kernel_name;
}

std::string safe_node_summary(
        size_t node_id, const GraphNode& node, int64_t segment_id) {
    std::ostringstream out;
    out << "node[" << node_id << "] kind=" << graph_node_kind_name(node.kind)
        << " segment=" << segment_id;
    switch (node.kind) {
    case GraphNodeKind::Kernel: {
        const auto& kernel = node.as_kernel();
        out << " kernel=" << graph_kernel_name(kernel) << " cores=";
        append_values(out, kernel.core_ids);
        out << " grid=";
        append_values(out, kernel.grid_dims);
        break;
    }
    case GraphNodeKind::Memcpy: {
        const auto& copy = node.as_memcpy();
        out << " copy=" << copy_kind_name(copy.kind)
            << " bytes=" << copy.bytes;
        break;
    }
    case GraphNodeKind::Memset: {
        const auto& fill = std::get<MemsetNodeData>(node.data);
        out << " bytes=" << fill.bytes
            << " value=" << static_cast<uint32_t>(fill.value);
        break;
    }
    case GraphNodeKind::Branch:
        out << " branch_key=0x" << std::hex << node.as_branch().branch_key;
        break;
    case GraphNodeKind::HostCallback: {
        const auto& callback = node.as_host_callback();
        out << " tier=" << static_cast<uint32_t>(callback.tier)
            << " outputs=" << callback.output_pool.size();
        break;
    }
    case GraphNodeKind::Tier3Oneshot: {
        const auto& oneshot = node.as_tier3_oneshot();
        out << " input_deps=" << oneshot.input_dep_node_ids.size()
            << " output_deps=" << oneshot.output_dep_node_ids.size();
        break;
    }
    case GraphNodeKind::Dma: {
        const auto& dma = node.as_dma();
        out << " variant=" << dma_variant_name(dma.variant)
            << " bytes=" << dma.bytes
            << " channel=" << static_cast<uint32_t>(dma.channel);
        break;
    }
    case GraphNodeKind::Barrier: {
        const auto& barrier = node.as_barrier_node();
        out << " self_stream=" << static_cast<uint32_t>(barrier.self_stream)
            << " target_stream="
            << static_cast<uint32_t>(barrier.target_stream);
        break;
    }
    case GraphNodeKind::ChildGraph:
        break;
    }
    return out.str();
}

std::vector<int64_t> graph_segment_ids(
        size_t node_count, const std::vector<Segment>& segments) {
    std::vector<int64_t> result(node_count, -1);
    for (const auto& segment : segments) {
        for (size_t i = segment.start_idx; i < segment.end_idx; ++i) {
            result[i] = static_cast<int64_t>(segment.segment_id);
        }
    }
    return result;
}

void append_segment_summary(std::ostringstream& out, const Segment& segment) {
    out << "segment[" << segment.segment_id << "] nodes=["
        << segment.start_idx << "," << segment.end_idx << ") cores=";
    append_values(out, segment.core_ids);
    out << " broadcast=" << (segment.queue_state.broadcast_mode ? 1 : 0)
        << " flush_icache=" << (segment.queue_state.flush_icache ? 1 : 0)
        << " replay_count=" << segment.replay_count;
#endif // RHINOFORGE_QWEN4_RUNTIME
}

const char* tier_name(HostCallbackTier t) {
    switch (t) {
        case HostCallbackTier::Tier1:  return "T1";
        case HostCallbackTier::Tier2:  return "T2";
        case HostCallbackTier::Tier3:  return "T3";
        case HostCallbackTier::Reject: return "Reject";
    }
    return "?";
}

std::string host_callback_op_name(const HostCallbackNodeData& d) {
    if (d.op_handle.has_value()) {
        return d.op_handle->schema().operator_name().name;
    }
    return "<no_op>";
}

std::string tier3_oneshot_op_name(const Tier3OneshotNodeData& d) {
    if (d.op_handle.has_value()) {
        return d.op_handle->schema().operator_name().name;
    }
    return "<no_op>";
}

// 一行节点摘要(用于 dump_replay_plan 文本)。
#if defined(RHINOFORGE_QWEN4_RUNTIME)
std::string render_node_line(size_t idx,
                             const GraphNode& n,
                             int64_t seg_id) {
    std::ostringstream o;
    o << "[" << std::setw(3) << std::setfill('0') << idx << "] "
      << std::setfill(' ') << std::left << std::setw(12)
      << node_kind_name(n.kind);
    switch (n.kind) {
    case GraphNodeKind::Kernel: {
        const auto& k = n.as_kernel();
        o << " " << kernel_node_name(k)
          << " cores=" << format_cores(k.core_ids)
          << " grid="  << format_grid(k.grid_dims)
          << " seg="   << seg_id;
        if (k.register_census.has_value()) {
            const auto& census = *k.register_census;
            o << " register_census="
              << (census.kind == GraphKernelRegisterCensus::Kind::TypedDdr
                      ? "typed_ddr" : "no_ddr");
            for (const auto& operand : census.operands) {
                o << " " << ddr_register_role_name(operand.abi.role)
                  << ":" << ddr_register_dtype_name(operand.dtype)
                  << "@" << operand.abi.reg_lo << "/"
                  << operand.abi.reg_hi;
            }
        }
        break;
    }
    case GraphNodeKind::Memcpy: {
        const auto& m = std::get<MemcpyNodeData>(n.data);
        o << " kind=" << copy_kind_name(m.kind)
          << " bytes=" << m.bytes
          << " src=" << format_hex(m.src_dev_addr)
          << " dst=" << format_hex(m.dst_dev_addr);
        break;
    }
    case GraphNodeKind::Memset: {
        const auto& m = std::get<MemsetNodeData>(n.data);
        o << " bytes=" << m.bytes
          << " val=" << static_cast<int>(m.value);
        break;
    }
    case GraphNodeKind::ChildGraph: {
        o << " child_graph";
        break;
    }
    case GraphNodeKind::Branch: {
        const auto& b = n.as_branch();
        o << " branch_key=" << format_hex(b.branch_key);
        if (!b.label.empty()) {
            o << " label=\"" << b.label << "\"";
        }
        if (!b.branch_signature.empty()) {
            o << " sig=" << b.branch_signature.to_string();
        }
        break;
    }
    case GraphNodeKind::HostCallback: {
        const auto& h = n.as_host_callback();
        o << " " << host_callback_op_name(h)
          << " tier=" << tier_name(h.tier)
          << " outputs=" << h.output_pool.size();
        if (!h.output_pool_dev_addrs.empty()) {
            o << " stable_dev=" << format_hex(h.output_pool_dev_addrs.front());
            if (h.output_pool_dev_addrs.size() > 1) {
                o << "..";
            }
        }
        break;
    }
    case GraphNodeKind::Tier3Oneshot: {
        const auto& t = n.as_tier3_oneshot();
        o << " " << tier3_oneshot_op_name(t)
          << " in_dep=" << t.input_dep_node_ids.size()
          << " out_dep=" << t.output_dep_node_ids.size()
          << " transient=" << t.transient_resource_ids.size();
        if (!t.last_output_dev_addrs.empty()) {
            o << " last_dev=" << format_hex(t.last_output_dev_addrs.front());
            if (t.last_output_dev_addrs.size() > 1) {
                o << "..";
            }
        }
        break;
    }
    case GraphNodeKind::Dma: {
        const auto& d = n.as_dma();
        const char* vname = (d.variant == DmaNodeData::Variant::Fixed)      ? "fixed"
                          : (d.variant == DmaNodeData::Variant::MutableSrc) ? "msrc"
                                                                            : "mdst";
        o << " variant=" << vname
          << " bytes=" << d.bytes
          << " ch="    << static_cast<int>(d.channel)
          << " src="   << format_hex(d.src_addr)
          << " dst="   << format_hex(d.dst_addr);
        if (d.variant != DmaNodeData::Variant::Fixed) {
            o << " live_base=" << format_hex(reinterpret_cast<uint64_t>(d.live_base))
              << " off="       << d.live_offset;
        }
        if (d.semantic_endpoint_id != 0) {
            o << " semantic_endpoint="
              << format_hex(d.semantic_endpoint_id);
            if (d.semantic_canonical_member_emission) {
                o << " canonical_member=1";
            }
            if (d.semantic_spm_peer_id != 0) {
                o << " typed_spm_peer=1";
            }
        }
        o << " seg=" << seg_id;
        break;
    }
    case GraphNodeKind::Barrier: {
        const auto& b = n.as_barrier_node();
        o << " self_stream="   << static_cast<int>(b.self_stream)
          << " target_stream=" << static_cast<int>(b.target_stream)
          << " seg=" << seg_id;
        break;
    }
    }
    return o.str();
}
#endif // RHINOFORGE_QWEN4_RUNTIME

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

#if !defined(RHINOFORGE_QWEN4_RUNTIME)
std::string graph_reason_without_addresses(const std::string& reason) {
    std::string out;
    for (size_t i = 0; i < reason.size();) {
        if (i + 2 < reason.size() && reason[i] == '0' &&
                (reason[i + 1] == 'x' || reason[i + 1] == 'X') &&
                std::isxdigit(static_cast<unsigned char>(reason[i + 2]))) {
            i += 2;
            while (i < reason.size() &&
                    std::isxdigit(static_cast<unsigned char>(reason[i]))) ++i;
            out += "<address>";
        } else {
            out += reason[i++];
        }
    }
    return out;
}

#endif // RHINOFORGE_QWEN4_RUNTIME
std::string render_node_jsonl(size_t idx,
                              const GraphNode& n,
                              int64_t seg_id) {
    std::ostringstream o;
    o << "{\"node_id\":" << idx
#if defined(RHINOFORGE_QWEN4_RUNTIME)
      << ",\"kind\":\"" << node_kind_name(n.kind)
#else // RHINOFORGE_QWEN4_RUNTIME
      << ",\"kind\":\"" << graph_node_kind_name(n.kind)
#endif // RHINOFORGE_QWEN4_RUNTIME
      << "\",\"segment_id\":" << seg_id;
    switch (n.kind) {
    case GraphNodeKind::Kernel: {
        const auto& k = n.as_kernel();
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << ",\"kernel\":\"" << json_escape(kernel_node_name(k)) << "\""
          << ",\"cores\":" << format_cores(k.core_ids)
          << ",\"grid\":"  << format_grid(k.grid_dims)
          << ",\"broadcast\":"
#else // RHINOFORGE_QWEN4_RUNTIME
        o << ",\"kernel\":\"" << json_escape(graph_kernel_name(k)) << "\""
          << ",\"cores\":";
        append_values(o, k.core_ids);
        o << ",\"grid\":";
        append_values(o, k.grid_dims);
        o << ",\"broadcast\":"
#endif // RHINOFORGE_QWEN4_RUNTIME
          << (k.queue_state.broadcast_mode ? "true" : "false");
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        if (k.register_census.has_value()) {
            const auto& census = *k.register_census;
            o << ",\"register_census_kind\":\""
              << (census.kind == GraphKernelRegisterCensus::Kind::TypedDdr
                      ? "typed_ddr" : "no_ddr")
              << "\",\"ddr_register_operands\":[";
            for (size_t i = 0; i < census.operands.size(); ++i) {
                if (i) o << ",";
                const auto& operand = census.operands[i];
                o << "{\"role\":\""
                  << ddr_register_role_name(operand.abi.role)
                  << "\",\"dtype\":\""
                  << ddr_register_dtype_name(operand.dtype)
                  << "\",\"reg_lo\":" << operand.abi.reg_lo
                  << ",\"reg_hi\":" << operand.abi.reg_hi << "}";
            }
            o << "]";
        }
#endif // RHINOFORGE_QWEN4_RUNTIME
        break;
    }
    case GraphNodeKind::Memcpy: {
        const auto& m = std::get<MemcpyNodeData>(n.data);
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << ",\"copy_kind\":\"" << copy_kind_name(m.kind) << "\""
          << ",\"bytes\":" << m.bytes
          << ",\"src_dev\":" << m.src_dev_addr
          << ",\"dst_dev\":" << m.dst_dev_addr;
#else // RHINOFORGE_QWEN4_RUNTIME
        o << ",\"copy_kind\":\"" << (m.kind == CopyKind::HOST_MEMCPY ? "host_memcpy" : copy_kind_name(m.kind)) << "\""
          << ",\"bytes\":" << m.bytes;
#endif // RHINOFORGE_QWEN4_RUNTIME
        break;
    }
    case GraphNodeKind::Memset: {
        const auto& m = std::get<MemsetNodeData>(n.data);
        o << ",\"bytes\":" << m.bytes
          << ",\"value\":" << static_cast<int>(m.value);
        break;
    }
    case GraphNodeKind::ChildGraph: {
        o << ",\"child\":true";
        break;
    }
    case GraphNodeKind::Branch: {
        const auto& b = n.as_branch();
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << ",\"branch_key\":" << b.branch_key
          << ",\"label\":\"" << json_escape(b.label) << "\"";
        if (!b.branch_signature.empty()) {
            o << ",\"branch_signature\":\""
              << json_escape(b.branch_signature.to_string()) << "\"";
        }
#else // RHINOFORGE_QWEN4_RUNTIME
        o << ",\"branch_key\":" << b.branch_key;
#endif // RHINOFORGE_QWEN4_RUNTIME
        break;
    }
    case GraphNodeKind::HostCallback: {
        const auto& h = n.as_host_callback();
        o << ",\"op\":\"" << json_escape(host_callback_op_name(h)) << "\""
          << ",\"tier\":\"" << tier_name(h.tier) << "\""
          << ",\"output_count\":" << h.output_pool.size()
#if defined(RHINOFORGE_QWEN4_RUNTIME)
          << ",\"stable_devs\":[";
        for (size_t i = 0; i < h.output_pool_dev_addrs.size(); ++i) {
            if (i) o << ",";
            o << h.output_pool_dev_addrs[i];
        }
        o << "],\"output_bytes\":[";
#else // RHINOFORGE_QWEN4_RUNTIME
          << ",\"output_bytes\":[";
#endif // RHINOFORGE_QWEN4_RUNTIME
        for (size_t i = 0; i < h.output_pool_bytes.size(); ++i) {
            if (i) o << ",";
            o << h.output_pool_bytes[i];
        }
        o << "]";
        break;
    }
    case GraphNodeKind::Tier3Oneshot: {
        const auto& t = n.as_tier3_oneshot();
        o << ",\"op\":\"" << json_escape(tier3_oneshot_op_name(t)) << "\""
          << ",\"input_dep_node_ids\":[";
        for (size_t i = 0; i < t.input_dep_node_ids.size(); ++i) {
            if (i) o << ",";
            o << t.input_dep_node_ids[i];
        }
        o << "],\"output_dep_node_ids\":[";
        for (size_t i = 0; i < t.output_dep_node_ids.size(); ++i) {
            if (i) o << ",";
            o << t.output_dep_node_ids[i];
        }
        o << "],\"transient_resource_ids\":[";
        for (size_t i = 0; i < t.transient_resource_ids.size(); ++i) {
            if (i) o << ",";
            o << t.transient_resource_ids[i];
        }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << "],\"last_output_dev_addrs\":[";
        for (size_t i = 0; i < t.last_output_dev_addrs.size(); ++i) {
            if (i) o << ",";
            o << t.last_output_dev_addrs[i];
        }
#endif // RHINOFORGE_QWEN4_RUNTIME
        o << "]";
        break;
    }
    case GraphNodeKind::Dma: {
        const auto& d = n.as_dma();
        const char* vname = (d.variant == DmaNodeData::Variant::Fixed)      ? "fixed"
                          : (d.variant == DmaNodeData::Variant::MutableSrc) ? "msrc"
                                                                            : "mdst";
        o << ",\"variant\":\""  << vname << "\""
          << ",\"bytes\":"      << d.bytes
#if defined(RHINOFORGE_QWEN4_RUNTIME)
          << ",\"channel\":"    << static_cast<int>(d.channel)
          << ",\"src_addr\":"   << d.src_addr
          << ",\"dst_addr\":"   << d.dst_addr;
        if (d.variant != DmaNodeData::Variant::Fixed) {
            o << ",\"live_base\":"   << reinterpret_cast<uint64_t>(d.live_base)
              << ",\"live_offset\":" << d.live_offset;
        }
#else // RHINOFORGE_QWEN4_RUNTIME
          << ",\"channel\":"    << static_cast<int>(d.channel);
#endif // RHINOFORGE_QWEN4_RUNTIME
        if (d.semantic_endpoint_id != 0) {
            o << ",\"semantic_endpoint_id\":"
              << d.semantic_endpoint_id;
            o << ",\"semantic_canonical_member_emission\":"
              << (d.semantic_canonical_member_emission ? "true" : "false");
            o << ",\"semantic_spm_peer_bound\":"
              << (d.semantic_spm_peer_id != 0 ? "true" : "false");
        }
        break;
    }
    case GraphNodeKind::Barrier: {
        const auto& b = n.as_barrier_node();
        o << ",\"self_stream\":"   << static_cast<int>(b.self_stream)
          << ",\"target_stream\":" << static_cast<int>(b.target_stream);
        break;
    }
    }
    o << "}";
    return o.str();
}

}  // namespace

std::string RpuKernelGraph::dump_replay_plan() const {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    std::ostringstream o;
    o << "GraphTree state=" << state_name(state_)
      << " replayable=" << (replayable_ ? "true" : "false")
      << " graph_size=" << nodes_.size()
      << " segments=" << segments_.size()
      << " boundary_flush=" << boundary_flush_ptrs_.size();
    if (has_built_signature_) {
        o << " has_built_sig=true";
    }
#else // RHINOFORGE_QWEN4_RUNTIME
    std::ostringstream out;
    out << "GraphReplayPlan state=" << graph_state_name(state_)
        << " replayable=" << (replayable_ ? "true" : "false")
        << " graph_size=" << nodes_.size()
        << " segments=" << segments_.size()
        << " boundary_flush_count=" << boundary_flush_ptrs_.size();
    if (has_built_signature_) out << " has_built_sig=true";
#endif // RHINOFORGE_QWEN4_RUNTIME
    if (!non_replayable_reason_.empty()) {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << " non_replayable_reason=\""
          << non_replayable_reason_ << "\"";
#else // RHINOFORGE_QWEN4_RUNTIME
        out << " non_replayable_reason=\""
            << json_escape(graph_reason_without_addresses(non_replayable_reason_)) << "\"";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    o << "\n";
    for (const auto& seg : segments_) {
        o << "  segment[" << seg.segment_id << "]"
          << " cores=" << format_cores(seg.core_ids)
          << " replay_count=" << seg.replay_count
          << " nodes=[" << seg.start_idx << ".." << seg.end_idx << ")"
          << "\n";
        for (size_t i = seg.start_idx; i < seg.end_idx; ++i) {
            o << "    " << render_node_line(i, nodes_[i], seg.segment_id)
              << "\n";
        }
#else // RHINOFORGE_QWEN4_RUNTIME
    out << "\n";
    for (const auto& segment : segments_) {
        out << "  ";
        append_segment_summary(out, segment);
        out << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if !defined(RHINOFORGE_QWEN4_RUNTIME)
    const auto segment_ids = graph_segment_ids(nodes_.size(), segments_);
#endif // RHINOFORGE_QWEN4_RUNTIME
    for (size_t i = 0; i < nodes_.size(); ++i) {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        if (segment_id_of(segments_, i) < 0) {
            o << "  inter-seg " << render_node_line(i, nodes_[i], -1)
              << "\n";
        }
#else // RHINOFORGE_QWEN4_RUNTIME
        out << "  " << safe_node_summary(i, nodes_[i], segment_ids[i]) << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    if (!boundary_flush_ptrs_.empty()) {
      o << "  boundary_flush_ptrs[" << boundary_flush_ptrs_.size() << "]:";
        for (size_t i = 0; i < boundary_flush_ptrs_.size(); ++i) {
            o << " " << format_hex(reinterpret_cast<uint64_t>(
                boundary_flush_ptrs_[i]));
        }
        o << "\n";
    }
    return o.str();
#else // RHINOFORGE_QWEN4_RUNTIME
    return out.str();
#endif // RHINOFORGE_QWEN4_RUNTIME
}

std::string RpuKernelGraph::dump_tree() const {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    std::ostringstream o;
    o << "GraphTree state=" << state_name(state_)
      << " replayable=" << (replayable_ ? "true" : "false")
      << " graph_size=" << nodes_.size()
      << " segments=" << segments_.size()
      << "\n";
    for (size_t s = 0; s < segments_.size(); ++s) {
        const auto& seg = segments_[s];
        size_t kn = (seg.end_idx > seg.start_idx)
                        ? (seg.end_idx - seg.start_idx) : 0;
        o << "  segment[" << seg.segment_id << "]"
          << " kernels=" << kn
          << " replay_count=" << seg.replay_count
          << "\n";
        o << "    NodeRange(start=" << seg.start_idx
          << ", end=" << seg.end_idx << ")\n";
        o << "      Queue(cores=" << format_cores(seg.core_ids)
          << ", broadcast=" << (seg.queue_state.broadcast_mode ? "1" : "0")
          << ", flush_icache=" << (seg.queue_state.flush_icache ? "1" : "0")
          << ")\n";
    }
    // 段间穿插的 data nodes:扫一遍 nodes_ 把 segment_id == -1 的列出来,定位
    // 哪些 data node 落在哪两个 segment 之间。
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (segment_id_of(segments_, i) < 0) {
            o << "  inter-seg " << render_node_line(i, nodes_[i], -1) << "\n";
#else // RHINOFORGE_QWEN4_RUNTIME
    std::ostringstream out;
    out << "GraphTree state=" << graph_state_name(state_)
        << " replayable=" << (replayable_ ? "true" : "false")
        << " graph_size=" << nodes_.size()
        << " segments=" << segments_.size()
        << " boundary_flush_count=" << boundary_flush_ptrs_.size() << "\n";
    const auto segment_ids = graph_segment_ids(nodes_.size(), segments_);
    for (const auto& segment : segments_) {
        out << "  ";
        append_segment_summary(out, segment);
        out << "\n";
        for (size_t i = segment.start_idx; i < segment.end_idx; ++i) {
            out << "    " << safe_node_summary(i, nodes_[i], segment_ids[i])
                << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
        }
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    if (!boundary_flush_ptrs_.empty()) {
        o << "  boundary_flush_ptrs (" << boundary_flush_ptrs_.size() << "):";
        for (auto p : boundary_flush_ptrs_) {
            o << " " << format_hex(reinterpret_cast<uint64_t>(p));
#else // RHINOFORGE_QWEN4_RUNTIME
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (segment_ids[i] < 0) {
            out << "  inter_segment "
                << safe_node_summary(i, nodes_[i], -1) << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
        }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        o << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    return o.str();
#else // RHINOFORGE_QWEN4_RUNTIME
    return out.str();
#endif // RHINOFORGE_QWEN4_RUNTIME
}

std::string RpuKernelGraph::dump_nodes_jsonl() const {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    std::ostringstream o;
#else // RHINOFORGE_QWEN4_RUNTIME
    std::ostringstream out;
    const auto ids = graph_segment_ids(nodes_.size(), segments_);
#endif // RHINOFORGE_QWEN4_RUNTIME
    for (size_t i = 0; i < nodes_.size(); ++i) {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        int64_t seg = segment_id_of(segments_, i);
        o << render_node_jsonl(i, nodes_[i], seg) << "\n";
#else // RHINOFORGE_QWEN4_RUNTIME
        out << render_node_jsonl(i, nodes_[i], ids[i]) << "\n";
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    return o.str();
#else // RHINOFORGE_QWEN4_RUNTIME
    return out.str();
#endif // RHINOFORGE_QWEN4_RUNTIME
}

std::string RpuKernelGraph::dump_kernel_args_jsonl() const {
    std::ostringstream o;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].kind != GraphNodeKind::Kernel) {
            continue;
        }
        const auto& kn = nodes_[i].as_kernel();
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#if RHINO_LAUNCH_HAS_DEV_PROGRAM_API
        uint64_t* args_data = nullptr;
        size_t args_size = 0;
        char* instr_data = nullptr;
        size_t instr_size = 0;
        kernels_[kn.kernel_idx]->get_kernel_args_instr(
            &args_data, &args_size, &instr_data, &instr_size);

        TORCH_CHECK(
            args_size % sizeof(uint64_t) == 0,
            "kernel args dump received a non-word-aligned byte size: ",
            args_size);
        const size_t arg_words = args_size / sizeof(uint64_t);
        const size_t max_words = std::min<size_t>(arg_words, 256);

        o << "{\"node_id\":" << i
          << ",\"kernel_idx\":" << kn.kernel_idx
          << ",\"kernel\":\"" << json_escape(kernel_node_name(kn)) << "\""
          << ",\"args_size\":" << args_size
          << ",\"arg_words\":" << arg_words
          << ",\"instr_size\":" << instr_size
          << ",\"args\":[";
        for (size_t j = 0; j < max_words; ++j) {
            if (j) o << ",";
            o << (args_data ? args_data[j] : 0);
        }
        o << "]}\n";
#else
        ::rhino_lkn::KernelLaunchFootprint footprint{};
        const uint32_t status =
            kernels_[kn.kernel_idx]->query_launch_footprint(&footprint);
        o << "{\"node_id\":" << i
          << ",\"kernel_idx\":" << kn.kernel_idx
          << ",\"kernel\":\"" << json_escape(kernel_node_name(kn)) << "\""
          << ",\"raw_state\":\"unavailable_in_release\""
          << ",\"query_status\":" << status
          << ",\"command_reservation_bytes\":"
          << footprint.command_reservation_bytes
          << ",\"code_reservation_bytes\":"
          << footprint.code_reservation_bytes << "}\n";
#endif
#else // RHINOFORGE_QWEN4_RUNTIME

        ::rhino_lkn::KernelLaunchFootprint footprint{};
        const uint32_t status =
            kernels_[kn.kernel_idx]->query_launch_footprint(&footprint);
        o << "{\"node_id\":" << i
          << ",\"kernel_idx\":" << kn.kernel_idx
          << ",\"kernel\":\"" << json_escape(graph_kernel_name(kn)) << "\""
          << ",\"raw_state\":\"unavailable_in_release\""
          << ",\"query_status\":" << status
          << ",\"command_reservation_bytes\":"
          << footprint.command_reservation_bytes
          << ",\"code_reservation_bytes\":"
          << footprint.code_reservation_bytes << "}\n";

#endif // RHINOFORGE_QWEN4_RUNTIME
    }
    return o.str();
}

std::string RpuKernelGraph::dump_segments_jsonl() const {
    std::ostringstream o;
    for (const auto& seg : segments_) {
        o << "{\"segment_id\":" << seg.segment_id
          << ",\"start_idx\":" << seg.start_idx
          << ",\"end_idx\":" << seg.end_idx
          << ",\"cores\":[";
        for (size_t i = 0; i < seg.core_ids.size(); ++i) {
            if (i) o << ",";
            o << static_cast<int>(seg.core_ids[i]);
        }
        o << "],\"replay_count\":" << seg.replay_count
          << ",\"signature_layer_hash\":" << seg.signature_layer_hash
          << ",\"node_indices\":[";
        for (size_t i = seg.start_idx; i < seg.end_idx; ++i) {
            if (i != seg.start_idx) o << ",";
            o << i;
        }
        o << "]}\n";
    }
    return o.str();
}

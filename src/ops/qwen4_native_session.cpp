// The Python boundary binds immutable weights and one prefix. All graph
// calls, speculative rows and index cursors below are native to this session.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/jit/python/module_python.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <c10/util/SmallVector.h>
#include <vector>
#include <future>
#include <optional>
#include <sys/mman.h>
#include "qwen4_ple_rows.h"
#include "qwen4_a2_private.h"
#include "qwen4_typed_decode.h"

at::Tensor qwen4_ple_m1_cpu_(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                             const at::Tensor&, const at::Tensor&, const at::Tensor&, int);

namespace py = pybind11;
namespace {
using Tensor = at::Tensor;
using Tensors = std::vector<Tensor>;
using IDs = std::vector<int64_t>;
using History = std::array<int64_t, 2>;
using Clock = std::chrono::steady_clock;
constexpr size_t lookback = 2048;

using Continuation = std::array<int64_t, 3>;
std::optional<Continuation> lookup_before_draft(const IDs &seen, int64_t anchor, size_t span = lookback) {
    const size_t n = seen.size(), begin = n > span ? n - span : 0;
    for (size_t length : {5u, 4u}) {
        if (n - begin < length + 3)
            continue;
        const auto suffix = seen.end() - (length - 1);
        std::optional<Continuation> found;
        for (size_t at = begin; at + length + 3 <= n; ++at) {
            if (seen[at + length - 1] != anchor ||
                !std::equal(suffix, seen.end(), seen.begin() + at))
                continue;
            Continuation tail;
            std::copy_n(seen.begin() + at + length, tail.size(), tail.begin());
            if (found && tail != *found)
                return {};
            found = tail;
        }
        if (found)
            return found;
    }
    return {};
}

std::optional<History> lookup_after_draft(const IDs &seen, int64_t anchor, int64_t draft, size_t span = lookback) {
    if (seen.size() < 6)
        return {};
    const size_t n = seen.size();
    const size_t begin = n > span ? n - span : 0;
    std::optional<History> prediction;
    for (size_t i = begin; i + 5 < n; ++i) {
        if (seen[i + 3] != draft || seen[i + 2] != anchor ||
            seen[i + 1] != seen[n - 1] || seen[i] != seen[n - 2])
            continue;
        History pair{seen[i + 4], seen[i + 5]};
        if (prediction && *prediction != pair)
            return {};
        prediction = pair;
    }
    return prediction;
}

constexpr int width = 2048;
constexpr int page_limit = 8192;

template <class T> T field(const py::dict &d, const char *key) { return d[key].cast<T>(); }

int64_t ceil_power(int64_t n) {
    int64_t cap = 1;
    while (cap < n)
        cap *= 2;
    return cap;
}
bool can_batch(int64_t pos, int rows) {
    if (rows != 2 && rows != 4)
        return false;
    auto cap = pos < 2051 ? 2051 : (pos < page_limit ? page_limit : ceil_power(pos + 1));
    return pos > 0 && pos + rows <= cap;
}

struct Graph {
    torch::jit::Object object;
    torch::jit::Method stack, update_gdn, stack_ple, hc, quantized, choose, choose_draft, correct, compact, copy;
    // Keep the capsule alive for the whole session, including any state
    // exports. The non-owning interface pointer is never shared across graphs.
    c10::intrusive_ptr<torch::CustomClassHolder> owner;
    qwen4::TypedDecode* direct = nullptr;
    explicit Graph(py::handle graph)
        : object(torch::jit::as_object(graph).value()), stack(object.get_method("stack")),
          update_gdn(object.get_method("stack_update_gdn_")),
          stack_ple(object.get_method("stack_ple")), hc(object.get_method("hc_spm")),
          quantized(object.get_method("quantized")),
          choose(object.get_method("choose")), choose_draft(object.get_method("choose_draft")),
          correct(object.get_method("correct_draft")), compact(object.get_method("compact_pages")),
          copy(object.get_method("compact_copy")) {
        // TorchScript graph doubles and other owners retain the boxed route.
        const c10::IValue value(object._ivalue());
        if (value.isCustomClass() && object._ivalue()->slots().size() == 1 &&
            object._ivalue()->getSlot(0).isCapsule()) {
            owner = object._ivalue()->getSlot(0).toCapsule();
            direct = dynamic_cast<qwen4::TypedDecode*>(owner.get());
        }
    }
    qwen4::TypedDecode* native() const {
        return qwen4_a2::current ? direct : nullptr;
    }
};

// Keep the same read-only mapping and FP8 lookup table used by prompt processing.
struct LexicalTable {
    py::object owner;
    std::array<int64_t, 3> mult;
    std::array<int64_t, 16> sizes, origins;
    std::array<float, 256> lut;
    std::array<uint16_t, 256> half_lut;
    std::shared_ptr<qwen4_ple::RowReader> reader;
    int fd = -1;
    const uint8_t *data;
    int64_t bytes, eos, budget, touched = 0;

    explicit LexicalTable(const py::dict &d)
        : owner(d["table"]), mult(field<decltype(mult)>(d, "multipliers")),
          sizes(field<decltype(sizes)>(d, "sizes")), origins(field<decltype(origins)>(d, "offsets")),
          eos(field<int64_t>(d, "eos")), budget(field<int64_t>(d, "budget")) {
        auto table = py::buffer(owner).request();
        auto codes = py::buffer(d["lookup"]).request();
        TORCH_CHECK(table.ndim == 2 && table.shape[1] == 128 && table.itemsize == 1 && table.strides[0] == 128 &&
                        table.strides[1] == 1 && codes.size == 256 && codes.itemsize == 2,
                    "invalid PLE mapping");
        if (d.contains("ple_reader")) {
            reader = field<std::shared_ptr<qwen4_ple::RowReader>>(d, "ple_reader");
            fd = field<int>(d, "ple_fd");
            TORCH_CHECK(reader && fd >= 0, "invalid parallel lexical reader");
            std::memcpy(half_lut.data(), codes.ptr, sizeof(half_lut));
        }
        data = static_cast<const uint8_t *>(table.ptr);
        bytes = table.size;
        for (size_t i = 0; i < lut.size(); ++i)
            lut[i] = float(static_cast<const c10::Half *>(codes.ptr)[i]);
        for (int h = 0; h < 16; ++h)
            TORCH_CHECK(origins[h] >= 0 && sizes[h] > 0 && origins[h] + sizes[h] <= bytes / 128,
                        "invalid lexical head extent");
    }
    Tensor read(const IDs &tokens, History history) {
        if (!reader && touched + 16 * int64_t(tokens.size()) > budget) {
            constexpr int64_t span = 1LL << 30;
            for (int64_t offset = 0; offset < bytes; offset += span)
                madvise(const_cast<uint8_t *>(data) + offset, std::min(span, bytes - offset), MADV_DONTNEED);
            touched = 0;
        }
        if (!reader) touched += 16 * tokens.size();
        auto out = at::empty({int64_t(tokens.size()), width}, at::TensorOptions().dtype(at::kFloat));
        auto *dst = out.data_ptr<float>();
        for (auto token : tokens) {
            // NumPy's signed-int64 multiplication wraps before the positive remainder.
            uint64_t two = uint64_t(token) * mult[0] ^ uint64_t(history[1]) * mult[1];
            uint64_t three = two ^ uint64_t(history[1] == eos ? eos : history[0]) * mult[2];
            std::array<int64_t, 16> rows;
            for (int h = 0; h < 16; ++h) {
                auto index = int64_t(h < 8 ? two : three) % sizes[h];
                if (index < 0)
                    index += sizes[h];
                rows[h] = origins[h] + index;
            }
            if (reader) {
                // The session and prefill share the same serialized worker pool
                // and descriptor. The model closes both after the last call.
                std::array<uint16_t, width> values;
                const int error = reader->read({fd, rows.data(), half_lut.data(), values.data(), rows.size(),
                                                bytes / 128});
                TORCH_CHECK(!error, "Qwen4 parallel PLE read failed with errno ", error);
                for (auto bits : values)
                    *dst++ = float(c10::Half(bits, c10::Half::from_bits()));
            } else {
                for (auto row : rows) {
                    auto *src = data + 128 * row;
                    for (int j = 0; j < 128; ++j)
                        *dst++ = lut[src[j]];
                }
            }
            history = {history[1], token};
        }
        return out;
    }
    std::future<Tensor> schedule(const IDs &ids, History h) {
        auto task = std::make_shared<std::packaged_task<Tensor()>>([this, ids, h] { return read(ids, h); });
        auto future = task->get_future();
        at::launch([task] { (*task)(); });
        return future;
    }
};

struct Bank {
    Tensor keys, values, raw, pool;
    Bank() = default;
    explicit Bank(const Tensors &t) {
        TORCH_CHECK(t.size() == 4, "invalid native attention bank");
        keys = t[0];
        values = t[1];
        raw = t[2];
        pool = t[3];
    }
    Tensors tensors() const { return {keys, values, raw, pool}; }
    int64_t capacity() const { return keys.dim() == 3 ? keys.size(0) : keys.size(1) * 16; }

    void reserve(Graph &g, int64_t pos, int64_t count, int64_t limit) {
        auto end = pos + count, cap = capacity();
        bool compact = pos >= page_limit;
        if ((keys.dim() == 3) == compact && end <= cap)
            return;
        auto options = keys.options();
        int64_t newcap = compact ? std::min((limit + 3) / 4 * 4, ceil_power(end) + 1024)
                                 : std::min<int64_t>(page_limit, std::max<int64_t>(256, ceil_power(end)));
        TORCH_CHECK(end <= newcap && (!compact || keys.dim() == 3 || pos == page_limit),
                    "invalid native KV transition");
        Tensor next_k, next_v;
        if (compact) {
            next_k = at::empty({newcap, 2, 256}, options);
            next_v = at::empty_like(next_k);
            if (keys.dim() == 3)
                g.copy({keys, values, next_k, next_v, pos});
            else
                g.compact({keys, values, next_k, next_v});
        } else {
            next_k = at::zeros({1, newcap / 16, 1, 16, 8, 16, 16}, options);
            next_v = at::zeros_like(next_k);
            next_k.narrow(1, 0, keys.size(1)).copy_(keys);
            next_v.narrow(1, 0, values.size(1)).copy_(values);
        }
        int64_t start = pos / 4 * 4;
        int64_t old_start = keys.dim() != 3 && raw.size(0) == page_limit ? 0 : cap - raw.size(0);
        auto new_raw = at::zeros({newcap - start, 128}, options);
        auto new_pool =
            at::zeros({compact ? std::max<int64_t>(4096, ceil_power((newcap + 3) / 4)) : 2048, 128}, options);
        if (pos > start)
            new_raw.narrow(0, 0, pos - start).copy_(raw.narrow(0, start - old_start, pos - start));
        if (start)
            new_pool.narrow(0, 0, start / 4).copy_(pool.narrow(0, 0, start / 4));
        keys = std::move(next_k);
        values = std::move(next_v);
        raw = std::move(new_raw);
        pool = std::move(new_pool);
        if (qwen4_a2::current) qwen4_a2::current->fresh(pool, start / 4);
    }
};

struct Target {
    std::array<Tensor, 30> banks;
    Tensor ple, hidden;
    History history;
    int64_t pos, next;
};
// Per-request ownership keeps speculative writes beyond the last committed
// cursor private, including during a cancelled stream or a page-layout change.
struct NativeDecodeSession {
    Target target;
    std::array<Bank, 10> attention;
    Bank shifted;
    explicit NativeDecodeSession(const py::dict &bound)
        : target{field<std::array<Tensor, 30>>(bound, "gdn"),
                 field<Tensor>(bound, "ple"),
                 field<Tensor>(bound, "hidden"),
                 field<History>(bound, "history"),
                 field<int64_t>(bound, "pos"),
                 field<int64_t>(bound, "first_token")} {
        auto banks = field<std::array<Tensors, 10>>(bound, "kv");
        for (size_t i = 0; i < attention.size(); ++i)
            attention[i] = Bank(banks[i]);
        if (bound.contains("shifted"))
            shifted = Bank(field<Tensors>(bound, "shifted"));
    }
};
template <class Rows> struct LayerRows {
    std::array<Rows, 30> gdn;
    Tensor ple, hidden, scores;
};

using Block = LayerRows<Tensors>;
// Keep any returned greedy snapshots inline. A resident trunk returns none.
using GreedyBlock = LayerRows<c10::SmallVector<Tensor, 1>>;

Tensor rms(const Tensor &x, const Tensor &gain) { return x * at::rsqrt(x.square().mean(-1, true) + 1e-6) * gain; }

// Expand a single contiguous BF16 row without a temporary Tensor view.
// Keeping the bits also preserves signed zero and NaN payloads.
Tensor embed_one(const Tensor &weights, int64_t token) {
    TORCH_CHECK(token >= 0 && token < weights.size(0), "invalid Qwen4 token");
    if (weights.device().is_cpu() && weights.scalar_type() == at::kBFloat16 &&
        weights.dim() == 2 && weights.size(1) == width && weights.is_contiguous() && !weights.is_neg()) {
        auto out = at::empty({1, width}, weights.options().dtype(at::kFloat));
        auto *dst = out.data_ptr<float>();
        const auto *src = weights.data_ptr<c10::BFloat16>() + token * width;
        for (int i = 0; i < width; ++i) {
            const uint32_t bits = uint32_t(src[i].x) << 16;
            std::memcpy(dst + i, &bits, sizeof(bits));
        }
        return out;
    }
    return weights.narrow(0, token, 1).to(at::kFloat);
}

struct Model {
    Graph graph;
    const bool optimize_m1;
    LexicalTable lexical;
    Tensor embeddings, gains, taps, draft_map, norm_e, norm_h;
    Tensors ple_params, head, scales, mixer, draft_head, draft_scales, draft_mixer;
    c10::OperatorHandle blend = c10::Dispatcher::singleton().findSchemaOrThrow("rpu::qwen4_ple_mix", "");
    Model(py::object g, const py::dict &d)
        : graph(g), optimize_m1(d.contains("optimize_m1") && field<bool>(d, "optimize_m1")),
          lexical(d), embeddings(field<Tensor>(d, "embeddings")), gains(field<Tensor>(d, "gains")),
          taps(field<Tensor>(d, "taps")), ple_params(field<Tensors>(d, "ple")),
          head(field<Tensors>(d, "target_head")), scales(field<Tensors>(d, "target_scales")),
          mixer(field<Tensors>(d, "target_mixer")) {
        TORCH_CHECK(!optimize_m1 || !d.contains("mtp_head"), "M1 optimizations require greedy decoding");
        if (d.contains("mtp_head")) {
            draft_head = field<Tensors>(d, "mtp_head");
            draft_scales = field<Tensors>(d, "mtp_scales");
            if (!d["mtp_map"].is_none())
                draft_map = field<Tensor>(d, "mtp_map");
            draft_mixer = field<Tensors>(d, "mtp_mixer");
            norm_e = field<Tensor>(d, "norm_e");
            norm_h = field<Tensor>(d, "norm_h");
        }
    }
    Tensor embed(const IDs &ids) const {
        if (optimize_m1 && ids.size() == 1)
            return embed_one(embeddings, ids[0]);
        auto index = at::from_blob(const_cast<int64_t *>(ids.data()), {int64_t(ids.size())}, at::kLong);
        return embeddings.index_select(0, index).to(at::kFloat);
    }
    Tensor choose(const Tensor &hidden, bool draft) {
        const auto &mix = draft ? draft_mixer : mixer;
        if (auto* target = optimize_m1 && !draft ? graph.native() : nullptr) {
            auto result = target->hc_spm(hidden, mix[0], mix[1], mix[2], std::nullopt);
            return target->choose(result.at(0), head, scales);
        }
        auto z = graph.hc({hidden, mix[0], mix[1], mix[2], c10::IValue()}).toTensorVector()[0];
        if (draft && draft_map.defined()) {
            auto local = graph.choose_draft({z, draft_head, draft_scales}).toTensor();
            return draft_map.index_select(0, local);
        }
        return graph.choose({z, draft ? draft_head : head, draft ? draft_scales : scales}).toTensor();
    }

    template <class Result>
    Tensor run_layers(Tensor x, const Target &previous, std::array<Bank, 10> &kv, Result &result, int first,
                      int layers, bool reuse_gdn) {
        int n = x.size(0);
        Tensors inputs;
        inputs.reserve(layers * 2);
        for (int i = first; i < first + layers; ++i) {
            if (i % 4 == 3) {
                auto &bank = kv[i / 4];
                inputs.insert(inputs.end(), {bank.keys, bank.values, bank.raw, bank.pool});
            } else
                inputs.push_back(previous.banks[i - i / 4]);
        }
        auto &stack = reuse_gdn ? graph.update_gdn : graph.stack;
        auto* target = reuse_gdn && optimize_m1 ? graph.native() : nullptr;
        auto rows = x.reshape({n, -1});
        if (auto* lease = qwen4_a2::current; lease && lease->spm_only) {
            auto* decoder = graph.native();
            TORCH_CHECK(optimize_m1 && n == 1 && decoder && first == 1 && layers == 39 &&
                        lease->held27 && lease->join27 && !lease->export27,
                        "Qwen4 lost private resident trunk");
            return decoder->stack_resident(rows, previous.pos, std::move(inputs)).view({1, 4, width});
        }
        auto outputs = target ? target->stack_update_gdn_(rows, first, layers, previous.pos, std::move(inputs))
                              : stack({rows, first, layers, previous.pos, std::move(inputs)}).toTensorVector();
        size_t j = 1;
        for (int i = first; i < first + layers; ++i) {
            if (i % 4 == 3)
                continue;
            TORCH_CHECK(j + n <= outputs.size(), "incomplete recurrent snapshot");
            result.gdn[i - i / 4].assign(outputs.begin() + j, outputs.begin() + j + n);
            j += n;
        }
        TORCH_CHECK(j == outputs.size(), "unexpected recurrent snapshot count");
        return outputs[0].view({n, 4, width});
    }
    template <class Result = Block>
    Result forward(const Target &prev, const IDs &ids, std::array<Bank, 10> &kv, int64_t limit,
                   bool reuse_gdn = false, int ple_slot = -1) {
        int n = ids.size();
        for (auto &bank : kv)
            bank.reserve(graph, prev.pos, n, limit);
        Result result;
        Tensor x, projected;
        if (optimize_m1) {
            TORCH_CHECK(n == 1, "M1 requires exactly one token");
            auto* target = graph.native();
            auto embedding = embed(ids);
            auto words = lexical.read(ids, prev.history);
            auto rows = target
                ? target->stack_ple(embedding, words, ple_params, prev.pos, prev.banks[0], reuse_gdn)
                : graph.stack_ple({embedding, words, ple_params, prev.pos, prev.banks[0], reuse_gdn}).toTensorVector();
            TORCH_CHECK(rows.size() == 2, "invalid first-layer output");
            result.gdn[0].push_back(rows[1]);
            x = rows[0].narrow(1, 0, 4 * width).view({1, 4, width});
            projected = rows[0].narrow(1, 4 * width, 5 * width);
        } else {
            auto table = lexical.schedule(ids, prev.history);
            try {
                x = run_layers(embed(ids).unsqueeze(1).expand({n, 4, width}), prev, kv, result, 0, 1, reuse_gdn);
            } catch (...) {
                table.wait();
                throw;
            }
            projected = graph.quantized({table.get(), Tensors{ple_params[0]}, Tensors{ple_params[1]}}).toTensor();
        }
        auto key = projected.narrow(1, 0, 4 * width);
        auto value = projected.narrow(1, 4 * width, width);
        if (optimize_m1) {
            x = qwen4_ple_m1_cpu_(x, key, value, gains, taps, prev.ple, ple_slot);
            result.ple = prev.ple;
        } else {
            torch::jit::Stack args{x, key, value, gains, taps, prev.ple};
            blend.callBoxed(&args);
            x = args[0].toTensor();
            result.ple = args[1].toTensor();
        }
        // The first graph pins the recurrent banks before joining the
        // compact stack. Only a full, non-exported lease may omit the
        // trunk's output banks. The first layer always owns its output.
        const auto *lease = qwen4_a2::current;
        const bool joined = lease && lease->held27 && lease->join27 &&
                            (reuse_gdn || lease->initial_load(prev.pos));
        if (optimize_m1 && (prev.pos < page_limit || joined)) {
            x = run_layers(x, prev, kv, result, 1, 39, reuse_gdn);
        } else {
            x = run_layers(x, prev, kv, result, 1, 19, reuse_gdn);
            x = run_layers(x, prev, kv, result, 20, 20, reuse_gdn);
        }
        result.hidden = x;
        result.scores = choose(x, false);
        return result;
    }
    Tensor mtp_input(int64_t token, const Tensor &hidden) {
        auto e = rms(embeddings.select(0, token).to(at::kFloat).view({1, width}), norm_e);
        return at::cat({e.unsqueeze(1), rms(hidden, norm_h)}, 1).reshape({1, 5 * width});
    }
    int64_t mtp_predict(Bank &bank, const Target &state, int64_t limit) {
        int64_t pos = state.pos - 1;
        bank.reserve(graph, pos, 1, limit);
        auto x = mtp_input(state.next, state.hidden);
        auto stream = graph.stack({x, 40, 1, pos, bank.tensors()}).toTensorVector()[0].view({1, 4, width});
        return choose(stream, true).item<int64_t>();
    }
    void mtp_update(Bank &bank, int64_t token, const Tensor &h, int64_t pos, int64_t limit) {
        bank.reserve(graph, pos, 1, limit);
        graph.correct({mtp_input(token, h), pos, bank.tensors()});
    }

    static Target take(const Target &prev, const Block &b, const IDs &ids, int used) {
        Target next = prev;
        for (size_t i = 0; i < next.banks.size(); ++i)
            next.banks[i] = b.gdn[i][used - 1];
        const auto history_rows = prev.ple.size(0);
        next.ple = used == int(ids.size()) ? b.ple
                                           : at::cat({prev.ple.narrow(0, used, history_rows - used),
                                                      b.ple.narrow(0, history_rows - ids.size(), used)});
        next.pos += used;
        next.history = prev.history;
        for (int i = 0; i < used; ++i)
            next.history = {next.history[1], ids[i]};
        next.hidden = b.hidden.narrow(0, used - 1, 1).clone();
        next.next = b.scores.data_ptr<int64_t>()[used - 1];
        return next;
    }

    py::dict generate(const py::dict &, int, int, const IDs &, bool, bool, py::object, py::object, bool);
};

py::dict Model::generate(const py::dict &bound, int count, int k, const IDs &stops, bool batch, bool export_state,
                         py::object progress, py::object cancelled, bool measure) {
    NativeDecodeSession active(bound);
    auto &state = active.target;
    auto &kv = active.attention;
    auto &shifted = active.shifted;
    // A serial verifier can cross the paged-to-compact boundary before its
    // proposal has been accepted. Preserve the bank layout at the published
    // cursor in case a stop token or a cancelled stream ends this round.
    std::array<Bank, 10> committed_kv;
    Bank committed_shifted;
    auto remember_banks = [&]() {
        if (export_state) {
            committed_kv = kv;
            committed_shifted = shifted;
        }
    };
    if (!optimize_m1)
        remember_banks();
    const bool lookup = k == 1 && bound.contains("proposal_context");
    IDs seen = lookup ? field<IDs>(bound, "proposal_context") : IDs{};
    int lookup_rounds = 0;
    const auto start = state.pos, limit = field<int64_t>(bound, "limit");
    TORCH_CHECK(count > 0 && start > 0 && count <= limit - start && (k == 0 || (k == 1 && !optimize_m1 && !draft_head.empty() && shifted.keys.defined())),
                "invalid native decode extent");
    lexical.touched = field<int64_t>(bound, "ple_rows");
    const bool notify = !progress.is_none(), poll = !cancelled.is_none();
    qwen4_a2::Lease private_greedy(optimize_m1 && !k && !notify && !poll, kv, state.banks);
    // A request ending at an unknown EOS may discard the private carry, but
    // must never export a DDR snapshot with an unknown final writeback.
    const int64_t final27 = start + count - 2;
    if (qwen4_a2::current == &private_greedy && (!export_state || stops.empty()) &&
        qwen4_a2::short_index_request(start, final27)) {
        private_greedy.short_request = std::all_of(kv.begin(), kv.end(), [&](const Bank& bank) {
            return bank.keys.dim() == 3 && bank.capacity() > final27;
        });
    }
    int64_t plan27 = -1;
    if (qwen4_a2::current == &private_greedy && count >= 4 &&
        (!export_state || stops.empty()) && final27 < 262144)
        plan27 = start + 1;
    // This is only a candidate. The decoder checks the exact HC graph
    // under its lock and may decline without changing the first append.
    if (plan27 >= 0 && graph.native() && mixer.size() == 3)
        private_greedy.plan_initial(kv, start, final27, export_state, mixer[1], mixer[2]);
    bool aborted = false;
    int accepted = 0, proposed = 0;
    IDs output;
    py::list visible;
    size_t published = 0;
    std::vector<double> proposal_time, verify_time, fix_time;
    auto stopped = [&](int64_t id) { return std::find(stops.begin(), stops.end(), id) != stops.end(); };
    auto now = [&]() { return measure ? Clock::now() : Clock::time_point{}; };
    auto record = [&](std::vector<double> &samples, Clock::time_point begin) {
        if (measure)
            samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
    };
    auto emit = [&]() {
        if (!notify)
            return;
        py::gil_scoped_acquire acquire;
        while (published < output.size())
            visible.append(output[published++]);
        try {
            progress(visible);
        } catch (py::error_already_set &e) {
            if (!e.matches(PyExc_ConnectionAbortedError))
                throw;
            aborted = true;
        }
    };
    {
        py::gil_scoped_release release;
        while (int(output.size()) < count) {
            if (poll) {
                py::gil_scoped_acquire acquire;
                if (cancelled().cast<bool>()) {
                    aborted = true;
                    break;
                }
            }
            int room = count - output.size();
            int64_t anchor = state.next;
            if (room == 1 || stopped(anchor)) {
                output.push_back(anchor);
                break;
            }
            if (!k) {
                output.push_back(anchor);
                emit();
                if (aborted)
                    break;
                if (optimize_m1) {
                    // GDN destination handles may be omitted only for a
                    // full initial lease with no publication or boundary store.
                    const int64_t step = state.pos - start;
                    if (!step)
                        state.ple = state.ple.clone();
                    TORCH_CHECK(!private_greedy.spm_only || private_greedy.ready_for_append(state.pos),
                                "Qwen4 lost the private recurrent lease before append");
                    if (state.pos == plan27) {
                        TORCH_CHECK(!private_greedy.held27, "Qwen4 recurrent range overlap");
                        plan27 = private_greedy.plan27(kv, state.pos, final27, export_state);
                    }
                    auto row = forward<GreedyBlock>(state, {anchor}, kv, limit, step > 0, step % 9);
                    if (private_greedy.held27) {
                        if (!step) {
                            TORCH_CHECK(private_greedy.initial_load(start) && private_greedy.join27 &&
                                        private_greedy.last27 == final27 &&
                                        private_greedy.export27 == export_state,
                                        "Qwen4 invalid initial GDN range");
                            plan27 = -1;
                        }
                        TORCH_CHECK(private_greedy.held27->current() && private_greedy.layer27 == 0 &&
                                    private_greedy.cursor27 == state.pos + 1,
                                    "Qwen4 lost private recurrent state before publication");
                    }
                    if (private_greedy.spm_only) {
                        TORCH_CHECK(!export_state && private_greedy.held27 && !private_greedy.export27 &&
                                    private_greedy.last27 == final27 && private_greedy.begin27 == start &&
                                    private_greedy.join27 && row.gdn[0].size() == 1,
                                    "Qwen4 lost full-request private GDN state");
                        state.banks[0] = std::move(row.gdn[0].front());
                    } else {
                        for (size_t i = 0; i < state.banks.size(); ++i)
                            state.banks[i] = std::move(row.gdn[i].front());
                    }
                    state.ple = std::move(row.ple);
                    state.hidden = std::move(row.hidden);
                    state.history = {state.history[1], anchor};
                    ++state.pos;
                    state.next = row.scores.data_ptr<int64_t>()[0];
                    if (private_greedy.held27 && state.pos == private_greedy.last27 + 1 &&
                        private_greedy.last27 < final27) {
                        TORCH_CHECK(private_greedy.export27, "Qwen4 missing recurrent boundary write");
                        private_greedy.held27.reset();
                        private_greedy.join27 = false;
                        private_greedy.decoder27 = nullptr;
                        private_greedy.cursor27 = -1;
                    }
                } else {
                    auto row = forward(state, {anchor}, kv, limit);
                    state = take(state, row, {anchor}, 1);
                    remember_banks();
                }
                continue;
            }
            if (room == 2) {
                auto row = forward(state, {anchor}, kv, limit);
                output.insert(output.end(), {anchor, row.scores.data_ptr<int64_t>()[0]});
                emit();
                break;
            }
            auto begin = now();
            IDs tokens{anchor};
            const bool can_extend = lookup && batch && room >= 4 && can_batch(state.pos, 4);
            auto proposal = can_extend ? lookup_before_draft(seen, anchor) : std::nullopt;
            if (proposal && std::none_of(proposal->begin(), proposal->end(), stopped)) {
                // Skipping draft scoring still requires its shifted KV row.
                mtp_update(shifted, anchor, state.hidden, state.pos - 1, limit);
                tokens.insert(tokens.end(), proposal->begin(), proposal->end());
            } else {
                const auto draft = mtp_predict(shifted, state, limit);
                tokens.push_back(draft);
                if (can_extend && !stopped(draft)) {
                    auto tail = lookup_after_draft(seen, anchor, draft);
                    if (tail && std::none_of(tail->begin(), tail->end(), stopped))
                        tokens.insert(tokens.end(), tail->begin(), tail->end());
                }
            }
            const int draft_count = static_cast<int>(tokens.size()) - 1;
            if (draft_count == 3)
                ++lookup_rounds;
            proposed += draft_count;
            record(proposal_time, begin);

            auto verify_begin = now();
            Target trial = state;
            Tensor first_hidden, continuation_hidden;
            int used = 0;
            if (batch && can_batch(state.pos, tokens.size())) {
                auto block = forward(state, tokens, kv, limit);
                auto *scores = block.scores.data_ptr<int64_t>();
                used = 1;
                while (size_t(used) < tokens.size() && scores[used - 1] == tokens[used]) {
                    if (stopped(tokens[used++]))
                        break;
                }
                record(verify_time, verify_begin);
                trial = take(state, block, tokens, used);
                first_hidden = block.hidden.narrow(0, 0, 1);
                if (lookup && used > 2)
                    continuation_hidden = block.hidden.narrow(0, 1, used - 2).clone();
            } else {
                for (auto token : tokens) {
                    if (used && trial.next != token)
                        break;
                    ++used;
                    if (stopped(token) || used == room)
                        break;
                    auto row = forward(trial, {token}, kv, limit);
                    if (used == 1)
                        first_hidden = row.hidden;
                    trial = take(trial, row, {token}, 1);
                }
                record(verify_time, verify_begin);
            }
            accepted += used - 1;
            output.insert(output.end(), tokens.begin(), tokens.begin() + used);
            emit();
            if (aborted || stopped(output.back()) || int(output.size()) == count)
                break;
            auto fix_begin = now();
            for (int i = 1; i < used; ++i) {
                auto h = i == 1 ? first_hidden : continuation_hidden.narrow(0, i - 2, 1);
                mtp_update(shifted, tokens[i], h, state.pos + i - 1, limit);
            }
            if (lookup) {
                seen.insert(seen.end(), tokens.begin(), tokens.begin() + used);
                if (seen.size() > 2 * lookback)
                    seen.erase(seen.begin(), seen.end() - lookback);
            }
            state = std::move(trial);
            remember_banks();
            record(fix_time, fix_begin);
        }
    }
    py::dict result;
    result["ids"] = output;
    result["ple_rows"] = lexical.touched;
    result["accepted"] = accepted;
    result["proposed"] = proposed;
    if (lookup)
        result["prompt_lookup_rounds"] = lookup_rounds;
    result["committed"] = state.pos - start;
    result["cancelled"] = aborted;
    if (measure) {
        py::dict timings;
        timings["proposal"] = proposal_time;
        timings["verify"] = verify_time;
        timings["fix"] = fix_time;
        result["metrics"] = std::move(timings);
    }
    if (private_greedy.held27) {
        TORCH_CHECK(private_greedy.held27->current() &&
                    (!export_state || state.pos == private_greedy.last27 + 1),
                    "Qwen4 incomplete private recurrent snapshot");
        private_greedy.held27.reset();
    }
    if (export_state && state.pos > start) {
        result["hidden"] = state.hidden;
        result["history"] = state.history;
        result["next"] = state.next;
        result["gdn"] = state.banks;
        // One rotation per published snapshot, never a view into the input prefix.
        const auto offset = (state.pos - start) % 9;
        result["ple"] = optimize_m1 && offset ? at::roll(state.ple, {-offset}, {0}) : state.ple;
        std::vector<Tensors> banks;
        // The greedy branch never writes KV beyond its committed cursor.
        for (const auto &b : optimize_m1 ? kv : committed_kv)
            banks.push_back(b.tensors());
        result["kv"] = std::move(banks);
        if (k)
            result["shifted"] = committed_shifted.tensors();
    }
    return result;
}
} // namespace

void bind_qwen4_session(py::module_ &m) {
    py::class_<Model>(m, "Qwen4Session").def(py::init<py::object, const py::dict &>()).def("generate", &Model::generate);
}

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>
#include "core/rpu_spm_allocator.h"

// Private experiment. A proof lives only inside a single synchronous,
// non-streaming, greedy native call. Never identify a generation by devaddr.
namespace qwen4_a2 {
constexpr int first_pos = 131072, end_pos = 163840;
constexpr int keep_rows = end_pos / 4;
constexpr int total_rows = 65536, row_bytes = 256;
constexpr int tail_bytes = (total_rows - keep_rows) * row_bytes;
static_assert(keep_rows == 5 * 8192 && tail_bytes == 6 * 1024 * 1024);

inline bool route(int mode, int stripe, int64_t pos, int64_t first, int64_t count) {
    return (mode == 1 || mode == 2) && stripe == 8192 && pos >= first_pos && pos < end_pos &&
           ((first == 1 && count == 19) || (first == 20 && count == 20));
}

// Preserve the existing 128-column BMM tile. Cover every completed
// four-token group, including the row appended by the current call.
inline int width27(int stripe, int64_t pos) {
    if ((stripe != 2048 && stripe != 4096 && stripe != 8192) ||
        pos < 2 * 8 * stripe || pos >= 4 * 8 * stripe) return 0;
    int width = (pos / (4 * 8 * 128) + 1) * 128;
    if (width % 192 == 0) width += 128;
    return width < stripe ? width : 0;
}

// The first generated token comes from prefill. Bound the cost of
// reading the entire index by the maximum number of actual appends.
// Keep the choice fixed across the split first step and the joined stack.
inline bool short_index_request(int64_t first, int64_t last) {
    return first >= 131072 && first <= last && last < 133120 && last - first < 8;
}

struct TailProof27 {
    const void *identity = nullptr;
    int64_t next = -1;
    int begin = 0, end = 0;
    bool clean = false;

    template<class Scan>
    bool visit(const void *id, int64_t pos, int lo, int hi, Scan scan, int64_t &hits) {
        if (!id || pos < 0 || pos >= 4 * total_rows || lo < (pos+1)/4 ||
            lo >= hi || hi > total_rows) return false;
        if (identity == id && next == pos && begin == lo && end == hi) {
            ++hits;
        } else {
            clean = scan();
        }
        identity = id;
        next = pos + 1;
        begin = lo;
        end = hi;
        return clean;
    }
};

inline bool zero_bytes(const void *data, size_t bytes = tail_bytes) {
    static constexpr unsigned char zeros[4096]{};
    static_assert(tail_bytes % sizeof(zeros) == 0);
    const auto *p = static_cast<const unsigned char *>(data);
    if (!data || !bytes || bytes % sizeof(zeros)) return false;
    for (size_t i = 0; i < bytes; i += sizeof(zeros))
        if (std::memcmp(p + i, zeros, sizeof(zeros))) return false;
    return true;
}

inline bool overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return !a || !b || !n || !m || a > UINT64_MAX - n || b > UINT64_MAX - m ||
           (a < b + m && b < a + n);
}

// A borrowed pool starts unknown. Only a newly allocated native zero pool
// with a prefix copy ending at or below keep_rows can skip its first scan.
struct Proof {
    const void *identity = nullptr;
    int64_t next = -1;
    bool clean = false;

    void fresh(const void *id, int64_t copied) {
        identity = id;
        next = -1;
        clean = copied >= 0 && copied <= keep_rows;
    }

    template<class Scan>
    bool visit(const void *id, int64_t pos, Scan scan, int64_t &fresh_hits, int64_t &hits) {
        if (!id || pos < first_pos || pos >= end_pos) return false;
        if (identity == id && next == pos) {
            ++hits;
        } else if (identity == id && next < 0 && clean) {
            ++fresh_hits;
        } else {
            clean = scan();
        }
        next = pos + 1;
        identity = id;
        return clean;
    }
};

struct Lease;
inline thread_local Lease *current = nullptr;
struct Lease {
    // Pointers to the owner's slots, not to a snapshot. Bank::reserve and
    // recurrent writeback replace their tensor handles between native steps.
    std::array<const at::Tensor *, 70> states{};
    std::array<Proof, 10> proofs{};
    std::array<TailProof27, 10> tails27{};
    Lease *const outer;
    bool short_request = false;

    // The native session owns these weights for the entire request.
    // They only identify a possible starting load, never a writable destination.
    const at::Tensor *initial_down = nullptr, *initial_up = nullptr;

    // Layer 0 always acquires its own output. When that layer admits
    // an entire request with no publication, the other 29 banks never
    // leave SPM. Keep their original handles exclusively as input owners.
    bool spm_only = false;
    static constexpr int stride27 = 2 * (4 * 1024 + 4 * 128 * 128);
    static constexpr int bytes27 = 30 * stride27;
    static_assert(stride27 % SpmAllocator::ALIGN == 0);
    std::optional<SpmAllocator::ScopedPersistent> held27;

    // Private M1 layout, low to high: optional immutable rows, index tiles,
    // then recurrent state. Only the first region depends on weight binding.
    // Keep GDN at its original address even when the number of tiles changes.
    static constexpr int gamma_bytes = 4096;
    static constexpr int mixer_offset = 2 * gamma_bytes;
    static constexpr int index_offset = mixer_offset + 1024;
    static constexpr int norm_stride = index_offset + 512;
    static constexpr int norm_bytes = 39 * norm_stride;
    // Layer 1+j is full attention iff j=2 mod 4. For a tight fit skip
    // the unused last 768 bytes of every GDN row. The ordinary placement
    // retains the uniform stride and its original graph addresses.
    static constexpr int gdn_row = mixer_offset + 768;
    static constexpr int packed_bytes = 29 * gdn_row + 10 * norm_stride;
    static_assert(norm_stride % SpmAllocator::ALIGN == 0 && gdn_row % SpmAllocator::ALIGN == 0);
    bool norms = false, packed_norms = false;
    int norm_offset(int j) const {
        return packed_norms ? j * gdn_row + (j + 1) / 4 * (norm_stride - gdn_row) : j * norm_stride;
    }
    std::vector<int64_t> norm_sources;

    int norm_space() const { return packed_norms ? packed_bytes : (norms ? norm_bytes : 0); }
    uint32_t tile_offset() const { return held27->offset() + norm_space(); }
    int64_t begin27 = -1, last27 = -1, cursor27 = -1;
    bool export27 = false, join27 = false;
    int layer27 = 0;
    const void *decoder27 = nullptr;

    bool eligible27(int64_t pos) const {
        return pos == begin27 && pos >= 2 && pos < last27 && last27 < 262144 &&
               (pos >= 8193 || last27 < 8192);
    }

    // Only a complete compact range may consume the prefix directly.
    // An unsuccessful attempt leaves the ordinary second-step plan intact.
    template<class Banks>
    bool plan_initial(const Banks& banks, int64_t pos, int64_t final, bool publish,
                      const at::Tensor& down, const at::Tensor& up) {
        // A prefix may already have grown past the first 1024 spare rows.
        // Keep the profiled initial tile for this stripe and require every
        // bank to cover the real append budget without reserve() moving it.
        if (current != this || held27 || begin27 >= 0 || pos < 32768 || pos >= 262144 ||
            final < pos + 2 || final >= 262144) return false;
        const int stripe = pos < 65536 ? 2048 : pos < 131072 ? 4096 : 8192;
        const int initial_width = width27(stripe, 16 * stripe);
        if (!initial_width || width27(stripe, pos) != initial_width ||
            width27(stripe, final) != initial_width) return false;
        for (const auto& bank : banks)
            if (bank.keys.dim() != 3 || bank.capacity() <= final) return false;
        begin27 = pos;
        last27 = final;
        export27 = publish;
        initial_down = &down;
        initial_up = &up;
        return true;
    }

    bool initial_load(int64_t pos) const {
        return initial_down && initial_up && current == this && eligible27(pos);
    }

    // A partial range may need a boundary store even without final export.
    // Only a successful first-layer acquisition can set this latch.
    bool start_spm_only(const void* decoder, int64_t pos) {
        if (spm_only || !decoder || !initial_load(pos) || !join27 || export27 ||
            !active27(decoder, pos, 0)) return false;
        spm_only = true;
        return true;
    }

    // A read-only prefix cannot resume from DDR if the lease disappears.
    // Validate the next first layer before it can reserve or write any bank.
    bool ready_for_append(int64_t pos) const {
        return spm_only && current == this && !outer && join27 && !export27 &&
               initial_down && initial_up && pos > begin27 && decoder27 &&
               active27(decoder27, pos, 0);
    }

    bool can_read_prefix(const void* decoder, int64_t pos, int first, int count) const {
        return spm_only && current == this && !outer && join27 && !export27 &&
               initial_down && initial_up && pos >= begin27 && decoder &&
               first == 1 && count == 39 && active27(decoder, pos, first);
    }

    // All ten banks may change storage during reserve(). Leave that append
    // outside the lease, then derive the next range from actual capacities.
    template<class Banks>
    int64_t plan27(const Banks& banks, int64_t pos, int64_t final, bool publish) {
        const bool compact = pos >= 8192;
        int64_t last = compact || final < 8192 ? final : 8191;
        initial_down = initial_up = nullptr;
        begin27 = last27 = -1;
        export27 = false;
        for (const auto& bank : banks) {
            if (bank.keys.dim() != (compact ? 3 : 7)) return pos + 1;
            if (bank.capacity() <= last) last = bank.capacity() - 1;
        }
        if (pos < last && (pos >= 8193 || last < 8192)) {
            begin27 = pos;
            last27 = last;
            // Even a session discarding its final state needs the live DDR
            // snapshot for the ordinary append between two resident ranges.
            export27 = publish || last < final;
        }
        return last < pos ? pos + 1 : last + 2;
    }

    // Place the index tiles directly below GDN. The final tile streams
    // all remaining layers. A failed tail check uses the whole reservation
    // as a single full-width staging area, invalidating every saved tile.
    static constexpr int max_rows = 10240;
    int keep_width = 0, keep_count = 0;
    int64_t keep_next = -1;
    std::array<const void*, 9> pool_id{};
    std::array<uint64_t, 9> pool_address{};

    int reserved_rows() const { return (keep_count + 1) * keep_width; }

    void plan_tiles(int limit) {
        keep_next = -1;
        keep_count = keep_width = 0;
        if (limit <= 0 || begin27 < 8193 || last27 <= begin27 || last27 >= 262144) return;
        int stripe = 512;
        while (32 * stripe <= begin27) stripe *= 2;
        if (last27 >= 32 * stripe) return;
        const int width = width27(stripe, begin27);
        if (width != width27(stripe, last27)) return;
        const int tile = width ? width : stripe;
        int slots = max_rows / tile - 1;
        if (slots <= 0 || 2 * tile < stripe) return;
        if (slots > limit) slots = limit;
        keep_count = slots < 9 ? slots : 9;
        keep_width = tile;
    }

    bool match_tiles(int64_t pos, int width, bool approved) {
        bool valid = approved && keep_count && keep_width == width && keep_next == pos;
        keep_next = -1;
        if (approved && keep_width == width) {
            for (int i = 0; i < keep_count; ++i) {
                const auto& pool = *states[4*i+3];
                const auto* id = pool.unsafeGetTensorImpl();
                const auto address = reinterpret_cast<uintptr_t>(pool.data_ptr());
                valid = valid && id && address && pool_id[i] == id && pool_address[i] == address;
                pool_id[i] = id;
                pool_address[i] = address;
            }
        }
        return valid;
    }

    void acquire27(const void *decoder, int limit = 0, bool keep_norms = false,
                   bool read_full_index = false) {
        norms = packed_norms = false;
        norm_sources.clear();
        auto& a = SPM_ALLOC;
        // Limit replay to one fixed placement, with a conservative 3 MiB
        // margin for the primed stack, HC and head temporary plans.
        if (!a.is_initialized() || a.super_persistent_used() || a.persistent_used() ||
            a.total_used() + bytes27 + 3 * 1024 * 1024 > a.SPM_PLANNING_BUDGET) return;
        // A complete stripe has no reusable partial bank. Retain the
        // normal allowance for the dense streaming slot and fixed norms.
        plan_tiles(read_full_index ? 0 : limit);
        // The initial 3 MiB check also guarantees this subtraction is safe.
        const size_t available = a.SPM_PLANNING_BUDGET - a.total_used() - bytes27 - 1440 * 1024;
        if (keep_norms && limit > 0 && eligible27(begin27)) {
            if (keep_count) {
                // A cold first bank cannot overlap with the previous sort. Keep
                // at least that bank plus one full streaming slot. Two tiles
                // always cover a whole stripe if the tail proof fails.
                const size_t tile = keep_width * row_bytes;
                int saved = keep_count;
                while (saved > 1 && (saved + 1) * tile + packed_bytes > available) --saved;
                if ((saved + 1) * tile + packed_bytes <= available) {
                    keep_count = saved;
                    packed_norms = reserved_rows() * row_bytes + norm_bytes > available;
                    norms = true;
                }
            } else {
                // In a range that can change width, allow even the widest
                // transient index. The paged path has no such allocation.
                const int scratch = begin27 >= 8193 ? 8192 * row_bytes : 0;
                norms = scratch + norm_bytes <= available;
            }
        }
        if (reserved_rows() * row_bytes > available) plan_tiles(0);
        held27.emplace(bytes27 + reserved_rows() * row_bytes + norm_space());
        decoder27 = decoder;
        cursor27 = begin27;
    }

    bool active27(const void *decoder, int64_t pos, int first) const {
        return held27 && held27->current() && decoder27 == decoder &&
               tile_offset() + reserved_rows() * row_bytes == SpmAllocator::SPM_USABLE - bytes27 &&
               pos == cursor27 && pos <= last27 && layer27 == first;
    }


    template<class Banks, class Gdn>
    Lease(bool enable, Banks &banks, Gdn &gdn) : outer(current) {
        current = nullptr;
        if (!enable || outer) return;
        for (int i = 0; i < 10; ++i) {
            auto &b = banks[i];
            states[4*i] = &b.keys;
            states[4*i + 1] = &b.values;
            states[4*i + 2] = &b.raw;
            states[4*i + 3] = &b.pool;
        }
        for (int i = 0; i < 30; ++i) states[40 + i] = &gdn[i];
        current = this;
    }
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() { current = outer; }

    void fresh(const at::Tensor &pool, int64_t copied) {
        for (int i = 0; i < 10; ++i)
            if (states[4*i + 3] == &pool) proofs[i].fresh(pool.unsafeGetTensorImpl(), copied);
    }
};
} // namespace qwen4_a2

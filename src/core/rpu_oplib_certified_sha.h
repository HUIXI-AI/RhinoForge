// Certified operator-library SHA-256 and ABI epoch shared across KernelCache
// and .rpubin provenance verification. Must match release/runtime-dependencies.json.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace rpu_oplib_identity {

inline constexpr int64_t kOpAbiEpoch = 3;

#if defined(RPU_OPLIB_SNAPSHOT_UNIT_TEST_SHA256)
inline constexpr std::string_view kPublishedOplibSha256 =
    RPU_OPLIB_SNAPSHOT_UNIT_TEST_SHA256;
#else
inline constexpr std::string_view kPublishedOplibSha256 =
    "91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096";
#endif

inline bool allow_uncertified_oplib_env() noexcept {
    return false;
}

}  // namespace rpu_oplib_identity

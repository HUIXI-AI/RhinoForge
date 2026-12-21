#pragma once
#if defined(RHINOFORGE_QWEN4_RUNTIME)

#include "rpu_sha256.h"
#endif // RHINOFORGE_QWEN4_RUNTIME

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <sstream>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <stdexcept>
#include <string>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <string_view>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <system_error>
#include <unordered_set>

namespace rpu_kernel_manifest {
#if defined(RHINOFORGE_QWEN4_RUNTIME)

inline constexpr std::uintmax_t kMaxManifestBytes = 1024 * 1024;
#endif // RHINOFORGE_QWEN4_RUNTIME

inline bool valid_kernel_name(const std::string& name) {
    if (name.empty() || name.size() > 255) return false;
    const auto alpha = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
    };
    const auto alnum = [&](char c) {
        return alpha(c) || (c >= '0' && c <= '9');
    };
    if (!alpha(name.front())) return false;
    for (char c : name) {
        if (!alnum(c)) return false;
    }
    return true;
}

#if defined(RHINOFORGE_QWEN4_RUNTIME)
inline bool valid_sha256_hex(std::string_view digest) {
    if (digest.size() != 64) return false;
    for (char c : digest) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

namespace detail {

inline std::string read_regular_file_bounded(
    const std::filesystem::path& path,
    std::uintmax_t max_bytes,
    const char* kind) {
#else // RHINOFORGE_QWEN4_RUNTIME
inline std::unordered_set<std::string> load(
    const std::filesystem::path& canonical_asset) {
    const std::filesystem::path manifest(canonical_asset.string() + ".kernels");
#endif // RHINOFORGE_QWEN4_RUNTIME
    std::error_code error;
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    if (!std::filesystem::is_regular_file(path, error) || error) {
        throw std::runtime_error(std::string(kind) +
                                 " is missing or is not a regular file: " +
                                 path.string());
#else // RHINOFORGE_QWEN4_RUNTIME
    if (!std::filesystem::is_regular_file(manifest, error) || error) {
        throw std::runtime_error("kernel manifest is missing or is not a regular file: " +
                                 manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    const auto size = std::filesystem::file_size(path, error);
    if (error || size > max_bytes) {
        throw std::runtime_error(std::string(kind) +
                                 " is unreadable or exceeds limit: " +
                                 path.string());
#else // RHINOFORGE_QWEN4_RUNTIME
    const auto size = std::filesystem::file_size(manifest, error);
    if (error || size > 1024 * 1024) {
        throw std::runtime_error("kernel manifest is unreadable or exceeds 1 MiB: " +
                                 manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(std::string(kind) + " cannot be opened: " +
                                 path.string());
    }
    std::string content(static_cast<std::size_t>(size), '\0');
    if (size > 0 &&
        !input.read(content.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error(std::string(kind) + " read failed: " +
                                 path.string());
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error(std::string(kind) +
                                 " size changed while reading: " +
                                 path.string());
    }
    return content;
}
#endif // RHINOFORGE_QWEN4_RUNTIME

#if defined(RHINOFORGE_QWEN4_RUNTIME)
struct ParsedHeader {
    bool is_v2 = false;
    std::uintmax_t declared_size = 0;
    std::string declared_sha256;
    std::size_t header_lines = 0;
};

inline std::unordered_set<std::string> parse_manifest_stream(
    std::istream& input,
    const std::string& label,
    std::uintmax_t expected_size,
    std::string_view expected_sha256,
    bool has_expected_sha256) {
#else // RHINOFORGE_QWEN4_RUNTIME
    std::ifstream input(manifest);
#endif // RHINOFORGE_QWEN4_RUNTIME
    std::string line;
    auto read_line = [&]() {
        if (!std::getline(input, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
    };
#if defined(RHINOFORGE_QWEN4_RUNTIME)

    if (!read_line() ||
        (line != "rhinoforge-kernels-v1" && line != "rhinoforge-kernels-v2")) {
        throw std::runtime_error("invalid kernel manifest header: " + label);
#else // RHINOFORGE_QWEN4_RUNTIME
    if (!read_line() || line != "rhinoforge-kernels-v1") {
        throw std::runtime_error("invalid kernel manifest header: " + manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    const bool is_v2 = (line == "rhinoforge-kernels-v2");
    if (has_expected_sha256 && !is_v2) {
        throw std::runtime_error(
            "kernel manifest v2 is required when verifying asset-sha256: " +
            label);
    }

#endif // RHINOFORGE_QWEN4_RUNTIME
    if (!read_line() || line.rfind("asset-size=", 0) != 0) {
        throw std::runtime_error("kernel manifest is missing asset-size: " +
#if defined(RHINOFORGE_QWEN4_RUNTIME)
                                 label);
#else // RHINOFORGE_QWEN4_RUNTIME
                                 manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
    const std::string size_text = line.substr(sizeof("asset-size=") - 1);
    std::uintmax_t declared_size = 0;
    const auto parsed = std::from_chars(
        size_text.data(), size_text.data() + size_text.size(), declared_size);
#if !defined(RHINOFORGE_QWEN4_RUNTIME)
    const auto asset_size = std::filesystem::file_size(canonical_asset, error);
#endif // RHINOFORGE_QWEN4_RUNTIME
    if (size_text.empty() || parsed.ec != std::errc{} ||
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        parsed.ptr != size_text.data() + size_text.size() ||
        declared_size != expected_size) {
#else // RHINOFORGE_QWEN4_RUNTIME
        parsed.ptr != size_text.data() + size_text.size() || error ||
        declared_size != asset_size) {
#endif // RHINOFORGE_QWEN4_RUNTIME
        throw std::runtime_error("kernel manifest asset-size mismatch: " +
#if defined(RHINOFORGE_QWEN4_RUNTIME)
                                 label);
    }

    std::size_t line_number = 2;
    if (is_v2) {
        if (!read_line() || line.rfind("asset-sha256=", 0) != 0) {
            throw std::runtime_error(
                "kernel manifest v2 is missing asset-sha256: " + label);
        }
        ++line_number;
        const std::string sha_text = line.substr(sizeof("asset-sha256=") - 1);
        if (!valid_sha256_hex(sha_text) || !has_expected_sha256 ||
            sha_text != expected_sha256) {
            throw std::runtime_error(
                "kernel manifest asset-sha256 mismatch: " + label);
        }
#else // RHINOFORGE_QWEN4_RUNTIME
                                 manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }

    std::unordered_set<std::string> names;
    std::string previous;
#if !defined(RHINOFORGE_QWEN4_RUNTIME)
    size_t line_number = 2;
#endif // RHINOFORGE_QWEN4_RUNTIME
    while (read_line()) {
        ++line_number;
        if (!valid_kernel_name(line)) {
            throw std::runtime_error("invalid kernel name at line " +
                                     std::to_string(line_number) + " of " +
#if defined(RHINOFORGE_QWEN4_RUNTIME)
                                     label);
#else // RHINOFORGE_QWEN4_RUNTIME
                                     manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
        }
        if (!previous.empty() && line <= previous) {
#if defined(RHINOFORGE_QWEN4_RUNTIME)
            throw std::runtime_error(
                "kernel names must be unique and sorted at line " +
                std::to_string(line_number) + " of " + label);
#else // RHINOFORGE_QWEN4_RUNTIME
            throw std::runtime_error("kernel names must be unique and sorted at line " +
                                     std::to_string(line_number) + " of " +
                                     manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
        }
        previous = line;
        names.insert(line);
    }
    if (!input.eof() || names.empty()) {
        throw std::runtime_error("kernel manifest is empty or unreadable: " +
#if defined(RHINOFORGE_QWEN4_RUNTIME)
                                 label);
#else // RHINOFORGE_QWEN4_RUNTIME
                                 manifest.string());
#endif // RHINOFORGE_QWEN4_RUNTIME
    }
    return names;
}

#if defined(RHINOFORGE_QWEN4_RUNTIME)
}  // namespace detail

inline std::unordered_set<std::string> load_from_text_or_path(
    const std::filesystem::path& manifest_path,
    std::uintmax_t expected_size,
    std::string_view expected_sha256 = {}) {
    if (!expected_sha256.empty() && !valid_sha256_hex(expected_sha256)) {
        throw std::runtime_error("invalid expected asset-sha256 for " +
                                 manifest_path.string());
    }
    const std::string text = detail::read_regular_file_bounded(
        manifest_path, kMaxManifestBytes, "kernel manifest");
    std::istringstream stream(text);
    return detail::parse_manifest_stream(stream, manifest_path.string(),
                                         expected_size, expected_sha256,
                                         !expected_sha256.empty());
}

inline std::unordered_set<std::string> load_from_text_or_path(
    const std::string& manifest_text_or_path,
    std::uintmax_t expected_size,
    std::string_view expected_sha256 = {}) {
    if (manifest_text_or_path.find('\n') != std::string::npos) {
        if (manifest_text_or_path.size() > kMaxManifestBytes) {
            throw std::runtime_error("kernel manifest text exceeds 1 MiB");
        }
        if (!expected_sha256.empty() && !valid_sha256_hex(expected_sha256)) {
            throw std::runtime_error(
                "invalid expected asset-sha256 for in-memory kernel manifest");
        }
        std::istringstream stream(manifest_text_or_path);
        return detail::parse_manifest_stream(
            stream, "<in-memory-kernel-manifest>", expected_size,
            expected_sha256, !expected_sha256.empty());
    }
    return load_from_text_or_path(
        std::filesystem::path(manifest_text_or_path), expected_size,
        expected_sha256);
}

inline std::unordered_set<std::string> load_from_text_or_path(
    const char* manifest_text_or_path,
    std::uintmax_t expected_size,
    std::string_view expected_sha256 = {}) {
    if (manifest_text_or_path == nullptr) {
        throw std::runtime_error("kernel manifest path/text is null");
    }
    return load_from_text_or_path(std::string(manifest_text_or_path),
                                  expected_size, expected_sha256);
}

inline std::unordered_set<std::string> load(
    const std::filesystem::path& canonical_asset) {
    const std::filesystem::path manifest(canonical_asset.string() + ".kernels");
    const std::string manifest_text = detail::read_regular_file_bounded(
        manifest, kMaxManifestBytes, "kernel manifest");

    const bool starts_with_v2 =
        manifest_text.rfind("rhinoforge-kernels-v2\n", 0) == 0 ||
        manifest_text.rfind("rhinoforge-kernels-v2\r\n", 0) == 0;

    if (starts_with_v2) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(canonical_asset, error) || error) {
            throw std::runtime_error(
                "operator asset is missing or is not a regular file: " +
                canonical_asset.string());
        }
        const auto asset_size =
            std::filesystem::file_size(canonical_asset, error);
        if (error) {
            throw std::runtime_error("operator asset size is unreadable: " +
                                     canonical_asset.string());
        }
        const std::string asset_bytes = detail::read_regular_file_bounded(
            canonical_asset, asset_size, "operator asset");
        const std::string asset_sha256 =
            rpu_payload_identity::sha256(asset_bytes);
        std::istringstream stream(manifest_text);
        return detail::parse_manifest_stream(
            stream, manifest.string(), asset_bytes.size(), asset_sha256, true);
    }

    std::error_code error;
    const auto asset_size = std::filesystem::file_size(canonical_asset, error);
    if (error) {
        throw std::runtime_error("kernel manifest asset-size mismatch: " +
                                 manifest.string());
    }
    std::istringstream stream(manifest_text);
    return detail::parse_manifest_stream(stream, manifest.string(), asset_size,
                                         {}, false);
}

#endif // RHINOFORGE_QWEN4_RUNTIME
}  // namespace rpu_kernel_manifest

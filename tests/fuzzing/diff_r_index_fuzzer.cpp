#include "../succinct/r_index_test_utils.hpp"
#include "algoat/succinct/fm_index.hpp"
#include "algoat/succinct/r_index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using algoat::succinct::FMIndex;
using algoat::succinct::RIndex;
using algoat::succinct::test_utils::naive_locate;

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 13U) {
        return 0;
    }

    const std::uint8_t mode = data[0] & 1U;
    std::uint32_t raw_n = 0;
    std::uint32_t query_raw1 = 0;
    std::uint32_t query_raw2 = 0;
    std::memcpy(&raw_n, data + 1U, sizeof(std::uint32_t));
    std::memcpy(&query_raw1, data + 5U, sizeof(std::uint32_t));
    std::memcpy(&query_raw2, data + 9U, sizeof(std::uint32_t));

    const std::span<const std::uint8_t> payload(data + 13U, size - 13U);

    std::string text;
    if (mode == 0U) {
        // Mode 0: Arbitrary binary byte strings up to 512 bytes
        const std::size_t n = std::min<std::size_t>(raw_n % 512U, payload.size());
        text.assign(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(n));
    } else {
        // Mode 1: Repetitive mutated corpus up to 4096 bytes
        const std::size_t base_len = 1U + (raw_n % 64U);
        const std::size_t copies = 2U + ((raw_n >> 8U) % 30U);
        const std::size_t capped_base = std::min<std::size_t>(base_len, payload.size());
        if (capped_base == 0U) {
            return 0;
        }
        const std::string base_str(payload.begin(),
                                   payload.begin() + static_cast<std::ptrdiff_t>(capped_base));
        text.reserve(capped_base * copies);
        for (std::size_t c = 0; c < copies; ++c) {
            text.append(base_str);
        }
        const std::size_t mutations = (raw_n >> 16U) % 32U;
        for (std::size_t m = 0; m < mutations && m < payload.size(); ++m) {
            const std::size_t pos =
                (static_cast<std::size_t>(payload[m]) * 131U + m * 17U) % text.size();
            text[pos] = static_cast<char>(static_cast<std::uint8_t>(text[pos]) ^ 0x01U);
        }
    }

    const RIndex r_idx{text};
    const FMIndex fm_idx{text};

    if (r_idx.text_length() != text.size() || r_idx.text_length() != fm_idx.text_length()) {
        __builtin_trap();
    }

    if (text.empty()) {
        if (r_idx.run_count() != 0U || r_idx.count("a") != 0U || !r_idx.locate("a").empty() ||
            !r_idx.extract(0, 4).empty()) {
            __builtin_trap();
        }
        return 0;
    }

    if (r_idx.run_count() < 2U || r_idx.run_count() > text.size() + 1U) {
        __builtin_trap();
    }

    // 1. Existing substring query: differential check against FMIndex & brute force
    const std::size_t p_start = query_raw1 % text.size();
    const std::size_t p_len =
        1U + ((query_raw1 >> 12U) % std::min<std::size_t>(16U, text.size() - p_start));
    const std::string_view pat1(text.data() + p_start, p_len);

    const std::vector<std::size_t> exp_locs1 = naive_locate(text, pat1);
    if (r_idx.count(pat1) != exp_locs1.size() || r_idx.count(pat1) != fm_idx.count(pat1)) {
        __builtin_trap();
    }
    if (r_idx.locate(pat1) != exp_locs1 || r_idx.locate(pat1) != fm_idx.locate(pat1)) {
        __builtin_trap();
    }

    // 2. Arbitrary fuzzer-supplied pattern (may be absent or contain 0x00/0x01/0xFF)
    const std::size_t pat2_len =
        std::min<std::size_t>(1U + ((query_raw1 >> 20U) % 8U), payload.size());
    const std::string pat2(payload.begin(),
                           payload.begin() + static_cast<std::ptrdiff_t>(pat2_len));
    if (r_idx.count(pat2) != fm_idx.count(pat2) || r_idx.locate(pat2) != fm_idx.locate(pat2)) {
        __builtin_trap();
    }

    // 3. Substring extraction (in-bounds and out-of-bounds clamping)
    const std::size_t ext_pos = query_raw2 % (text.size() + 3U);
    const std::size_t ext_len = (query_raw2 >> 12U) % (text.size() + 5U);
    if (r_idx.extract(ext_pos, ext_len) != fm_idx.extract(ext_pos, ext_len)) {
        __builtin_trap();
    }

    // 4. Copy & move semantics under ASan/UBSan
    RIndex copy_idx = r_idx;
    RIndex move_idx = std::move(copy_idx);
    if (move_idx.count(pat1) != exp_locs1.size() || move_idx.extract(p_start, p_len) != pat1) {
        __builtin_trap();
    }

    return 0;
}

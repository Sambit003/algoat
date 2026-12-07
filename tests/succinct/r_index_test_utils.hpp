#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace algoat::succinct::test_utils {

[[nodiscard]] inline std::vector<std::size_t> naive_locate(std::string_view text,
                                                           std::string_view pattern) {
    std::vector<std::size_t> positions;
    if (pattern.empty() || text.empty()) {
        return positions;
    }
    std::size_t pos = text.find(pattern, 0);
    while (pos != std::string_view::npos) {
        positions.push_back(pos);
        pos = text.find(pattern, pos + 1U);
    }
    return positions;
}

[[nodiscard]] inline std::string generate_repetitive_dna(std::size_t base_len, std::size_t copies,
                                                         std::size_t mutations_per_copy,
                                                         std::uint64_t seed) {
    constexpr std::array<char, 4> kBases = {'A', 'C', 'G', 'T'};
    std::mt19937_64 rng(seed);

    std::string base;
    base.reserve(base_len);
    for (std::size_t i = 0; i < base_len; ++i) {
        base.push_back(kBases[rng() & 3U]);
    }

    std::string corpus;
    corpus.reserve(base_len * copies);
    for (std::size_t c = 0; c < copies; ++c) {
        std::string copy = base;
        for (std::size_t m = 0; m < mutations_per_copy; ++m) {
            const std::size_t pos = rng() % base_len;
            copy[pos] = kBases[(rng() + 1U) & 3U];
        }
        corpus.append(copy);
    }
    return corpus;
}

} // namespace algoat::succinct::test_utils

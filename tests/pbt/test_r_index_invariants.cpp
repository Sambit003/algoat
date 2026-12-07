#include "../succinct/r_index_test_utils.hpp"

#include <algoat/succinct/fm_index.hpp>
#include <algoat/succinct/r_index.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using algoat::succinct::FMIndex;
using algoat::succinct::RIndex;
using algoat::succinct::test_utils::naive_locate;

// ============================================================================
// 1. Invariant: Count and locate match naive oracle & FMIndex on arbitrary bytes
// ============================================================================

RC_GTEST_PROP(RIndexPBT, CountAndLocateEquivalenceArbitraryBytes,
              (const std::vector<std::uint8_t>& raw_bytes)) {
    const std::string text(raw_bytes.begin(), raw_bytes.end());
    const RIndex r_idx{std::span<const std::uint8_t>(raw_bytes)};
    const FMIndex fm_idx{std::span<const std::uint8_t>(raw_bytes)};

    RC_ASSERT(r_idx.text_length() == raw_bytes.size());
    if (raw_bytes.empty()) {
        RC_ASSERT(r_idx.run_count() == 0U);
        RC_ASSERT(r_idx.count("a") == 0U);
        RC_ASSERT(r_idx.locate("a").empty());
        return;
    }

    RC_ASSERT(r_idx.run_count() >= 2U);
    RC_ASSERT(r_idx.run_count() <= raw_bytes.size() + 1U);

    const std::size_t start = *rc::gen::inRange<std::size_t>(0U, raw_bytes.size());
    const std::size_t max_len = std::min<std::size_t>(12U, raw_bytes.size() - start);
    const std::size_t len = *rc::gen::inRange<std::size_t>(1U, max_len + 1U);
    const std::string_view pattern(text.data() + start, len);

    const std::vector<std::size_t> expected = naive_locate(text, pattern);
    RC_ASSERT(r_idx.count(pattern) == expected.size());
    RC_ASSERT(r_idx.count(pattern) == fm_idx.count(pattern));

    const std::vector<std::size_t> locs = r_idx.locate(pattern);
    RC_ASSERT(locs == expected);
    RC_ASSERT(locs == fm_idx.locate(pattern));
    for (std::size_t i = 1U; i < locs.size(); ++i) {
        RC_ASSERT(locs[i - 1U] < locs[i]);
    }
}

// ============================================================================
// 2. Invariant: Arbitrary/absent patterns never false-positive
// ============================================================================

RC_GTEST_PROP(RIndexPBT, ArbitraryPatternEquivalence,
              (const std::string& text, const std::string& pattern)) {
    const RIndex r_idx{text};
    const FMIndex fm_idx{text};

    RC_ASSERT(r_idx.count(pattern) == fm_idx.count(pattern));
    RC_ASSERT(r_idx.locate(pattern) == fm_idx.locate(pattern));
}

// ============================================================================
// 3. Invariant: Extract recovers original text & matches FMIndex clamping
// ============================================================================

RC_GTEST_PROP(RIndexPBT, ExtractRoundTripAndBounds, (const std::vector<std::uint8_t>& raw_bytes)) {
    const std::string text(raw_bytes.begin(), raw_bytes.end());
    const RIndex r_idx{text};
    const FMIndex fm_idx{text};

    const std::size_t pos = *rc::gen::inRange<std::size_t>(0U, raw_bytes.size() + 4U);
    const std::size_t len = *rc::gen::inRange<std::size_t>(0U, raw_bytes.size() + 8U);

    const std::string r_ext = r_idx.extract(pos, len);
    const std::string fm_ext = fm_idx.extract(pos, len);
    RC_ASSERT(r_ext == fm_ext);

    if (pos < text.size()) {
        RC_ASSERT(r_ext == text.substr(pos, std::min(len, text.size() - pos)));
    } else {
        RC_ASSERT(r_ext.empty());
    }
}

// ============================================================================
// 4. Invariant: Repetitive mutated corpora maintain full FMIndex equivalence
// ============================================================================

RC_GTEST_PROP(RIndexPBT, RepetitiveMutatedCorpusEquivalence,
              (const std::vector<std::uint8_t>& seed_bytes)) {
    RC_PRE(!seed_bytes.empty());

    const std::size_t base_len = std::min<std::size_t>(seed_bytes.size(), 64U);
    const std::size_t copies = *rc::gen::inRange<std::size_t>(2U, 12U);
    const std::size_t mutations = *rc::gen::inRange<std::size_t>(0U, copies * 2U);

    std::string corpus;
    corpus.reserve(base_len * copies);
    for (std::size_t c = 0; c < copies; ++c) {
        for (std::size_t i = 0; i < base_len; ++i) {
            corpus.push_back(static_cast<char>(seed_bytes[i] & 0x03U));
        }
    }
    for (std::size_t m = 0; m < mutations; ++m) {
        const std::size_t pos = *rc::gen::inRange<std::size_t>(0U, corpus.size());
        corpus[pos] = static_cast<char>((static_cast<std::uint8_t>(corpus[pos]) + 1U) & 0x03U);
    }

    const RIndex r_idx{corpus};
    const FMIndex fm_idx{corpus};
    RC_ASSERT(r_idx.text_length() == corpus.size());

    const std::size_t p_start = *rc::gen::inRange<std::size_t>(0U, corpus.size());
    const std::size_t p_len = *rc::gen::inRange<std::size_t>(
        1U, std::min<std::size_t>(10U, corpus.size() - p_start) + 1U);
    const std::string_view pat(corpus.data() + p_start, p_len);

    RC_ASSERT(r_idx.count(pat) == fm_idx.count(pat));
    RC_ASSERT(r_idx.locate(pat) == fm_idx.locate(pat));

    const std::size_t e_pos = *rc::gen::inRange<std::size_t>(0U, corpus.size());
    const std::size_t e_len = *rc::gen::inRange<std::size_t>(0U, corpus.size() - e_pos + 1U);
    RC_ASSERT(r_idx.extract(e_pos, e_len) == corpus.substr(e_pos, e_len));
}

} // namespace

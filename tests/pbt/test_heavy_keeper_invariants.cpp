#include "algoat/sketches/heavy_keeper.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// 1. Structural Heap, Ordering, Uniqueness, and Constant Memory Invariants
// ============================================================================

RC_GTEST_PROP(HeavyKeeperPBT, TopKInvariantsAndConstantMemory,
              (const std::vector<std::pair<uint64_t, uint16_t>>& stream)) {
    constexpr std::size_t kK = 16;
    HeavyKeeper<uint64_t, kK, 4, 256> hk(1.08, 0x12345678ULL);
    const std::size_t initial_bytes = hk.size_in_bytes();

    for (const auto& [raw_key, raw_count] : stream) {
        const uint64_t key = raw_key % 128ULL;
        const uint64_t count = static_cast<uint64_t>(raw_count % 64U);
        hk.update(key, count);
    }

    RC_ASSERT(hk.size_in_bytes() == initial_bytes);

    const auto top = hk.top_k();
    RC_ASSERT(top.size() <= kK);

    std::unordered_set<uint64_t> seen;
    for (std::size_t i = 0; i < top.size(); ++i) {
        RC_ASSERT(top[i].estimated_frequency > 0ULL);
        RC_ASSERT(seen.insert(top[i].key).second);
        RC_ASSERT(hk.estimate(top[i].key) == top[i].estimated_frequency);
        if (i > 0) {
            RC_ASSERT(top[i - 1].estimated_frequency >= top[i].estimated_frequency);
            if (top[i - 1].estimated_frequency == top[i].estimated_frequency) {
                RC_ASSERT(top[i - 1].key < top[i].key);
            }
        }
    }
}

// ============================================================================
// 2. Exact Frequency Tracking When Distinct Keys <= K (Generous Width)
// ============================================================================

RC_GTEST_PROP(HeavyKeeperPBT, ExactCountsWhenDistinctKeysAtMostK,
              (const std::vector<std::pair<uint8_t, uint16_t>>& stream)) {
    constexpr std::size_t kK = 16;
    HeavyKeeper<uint64_t, kK, 4, 2048> hk(1.08, 0xABCDEF01ULL);
    std::unordered_map<uint64_t, uint64_t> exact;

    for (const auto& [raw_key, raw_count] : stream) {
        const uint64_t key = static_cast<uint64_t>(raw_key % kK);
        const uint64_t count = static_cast<uint64_t>(raw_count % 500U) + 1ULL;
        hk.update(key, count);
        exact[key] += count;
    }

    for (const auto& [key, true_freq] : exact) {
        RC_ASSERT(hk.estimate(key) == true_freq);
    }

    const auto top = hk.top_k();
    RC_ASSERT(top.size() == exact.size());
    for (const auto& hh : top) {
        RC_ASSERT(exact.at(hh.key) == hh.estimated_frequency);
    }
}

// ============================================================================
// 3. Clear Restores Bit-Exact Deterministic Replay
// ============================================================================

RC_GTEST_PROP(HeavyKeeperPBT, ClearRestoresExactDeterministicReplay,
              (const std::vector<uint64_t>& keys)) {
    HeavyKeeper<uint64_t, 8, 4, 128> hk(1.08, 0xCAFEBABEULL);

    for (uint64_t k : keys) {
        hk.update(k % 64ULL, 1);
    }
    const auto first_top = hk.top_k();

    hk.clear();
    RC_ASSERT(hk.top_k().empty());
    for (uint64_t k : keys) {
        RC_ASSERT(hk.estimate(k % 64ULL) == 0ULL);
    }

    for (uint64_t k : keys) {
        hk.update(k % 64ULL, 1);
    }
    const auto second_top = hk.top_k();

    RC_ASSERT(first_top == second_top);
}

// ============================================================================
// 4. Non-Power-of-Two Width and Custom Small Decay Parameter Invariants
// ============================================================================

RC_GTEST_PROP(HeavyKeeperPBT, NonPowerOfTwoWidthAndCustomDecay,
              (const std::vector<std::pair<uint64_t, uint32_t>>& stream)) {
    constexpr std::size_t kK = 12;
    // b = 1.005 exercises the high-radix LUT path; Width = 100 exercises Lemire fast-range
    HeavyKeeper<uint64_t, kK, 3, 100> hk(1.005, 0x5555AAAAULL);
    const std::size_t initial_bytes = hk.size_in_bytes();

    for (const auto& [raw_key, raw_count] : stream) {
        const uint64_t key = raw_key % 200ULL;
        const uint64_t count = static_cast<uint64_t>(raw_count % 2000U);
        hk.update(key, count);
    }

    RC_ASSERT(hk.size_in_bytes() == initial_bytes);
    const auto top = hk.top_k();
    RC_ASSERT(top.size() <= kK);
    for (std::size_t i = 0; i < top.size(); ++i) {
        RC_ASSERT(top[i].estimated_frequency > 0ULL);
        RC_ASSERT(hk.estimate(top[i].key) == top[i].estimated_frequency);
        if (i > 0) {
            RC_ASSERT(top[i - 1].estimated_frequency >= top[i].estimated_frequency);
        }
    }
}

// ============================================================================
// 5. Sketch-Only Mode (K == 0) Invariants
// ============================================================================

RC_GTEST_PROP(HeavyKeeperPBT, ZeroCapacitySketchOnlyInvariants,
              (const std::vector<uint64_t>& keys)) {
    HeavyKeeper<uint64_t, 0, 4, 128> hk(1.08, 42ULL);
    const std::size_t expected_bytes = std::size_t{4} * 128U * 4U;
    RC_ASSERT(hk.size_in_bytes() == expected_bytes);

    for (uint64_t k : keys) {
        hk.update(k % 64ULL, 1);
    }

    RC_ASSERT(hk.size_in_bytes() == expected_bytes);
    RC_ASSERT(hk.top_k().empty());
}

#include "algoat/sketches/quotient_filter.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <iterator>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <unordered_map>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// 1. QuotientFilter: Zero False Negatives & Multiset Lower Bound under Ops
// ============================================================================

RC_GTEST_PROP(QuotientFilterPBT, InterleavedInsertRemoveZeroFalseNegatives, ()) {
    const auto q = static_cast<std::size_t>(*rc::gen::inRange(3, 8)); // 8..128 slots
    const auto op_count = static_cast<std::size_t>(*rc::gen::inRange(1, 200));
    const auto key_domain = static_cast<std::uint64_t>(*rc::gen::inRange(4, 64));

    QuotientFilter<std::uint64_t, 12> qf(q);
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::size_t total_inserted = 0;

    for (std::size_t step = 0; step < op_count; ++step) {
        const auto action = *rc::gen::inRange(0, 3); // 0,1 = insert; 2 = remove existing
        if (action < 2 || oracle.empty()) {
            const auto key =
                static_cast<std::uint64_t>(*rc::gen::inRange<std::uint64_t>(0, key_domain));
            const bool ok = qf.insert(key);
            if (ok) {
                ++oracle[key];
                ++total_inserted;
            } else {
                RC_ASSERT(qf.occupied_slots() == qf.capacity());
            }
        } else {
            // Only delete a key that is currently in the oracle (guarantees zero false negatives)
            const auto idx =
                static_cast<std::size_t>(*rc::gen::inRange<std::size_t>(0, oracle.size()));
            auto it = oracle.begin();
            std::advance(it, static_cast<std::ptrdiff_t>(idx));
            const std::uint64_t key = it->first;
            RC_ASSERT(qf.remove(key));
            --total_inserted;
            if (--(it->second) == 0ULL) {
                oracle.erase(it);
            }
        }

        RC_ASSERT(qf.occupied_slots() == total_inserted);
        for (const auto& [k, cnt] : oracle) {
            RC_ASSERT(qf.contains(k));
            RC_ASSERT(qf.count(k) >= cnt);
        }
    }

    // Drain every remaining item: filter must become completely empty
    for (auto& [k, cnt] : oracle) {
        for (std::uint64_t c = 0; c < cnt; ++c) {
            RC_ASSERT(qf.remove(k));
        }
    }
    RC_ASSERT(qf.occupied_slots() == 0U);
    RC_ASSERT(qf.load_factor() == 0.0);
}

// ============================================================================
// 2. QuotientFilter: Resize Preserves Zero False Negatives & Counts
// ============================================================================

RC_GTEST_PROP(QuotientFilterPBT, ResizePreservesAllElements,
              (const std::vector<std::uint64_t>& keys)) {
    const auto q = static_cast<std::size_t>(*rc::gen::inRange(3, 7));
    QuotientFilter<std::uint64_t, 12> qf(q);

    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    for (std::uint64_t k : keys) {
        if (qf.insert(k)) {
            ++oracle[k];
        }
    }

    const std::size_t expected_slots = qf.occupied_slots();
    const auto delta = static_cast<std::size_t>(*rc::gen::inRange(1, 4));
    qf.resize(q + delta);

    RC_ASSERT(qf.quotient_bits() == q + delta);
    RC_ASSERT(qf.remainder_bits() == 12U - delta);
    RC_ASSERT(qf.occupied_slots() == expected_slots);

    for (const auto& [k, cnt] : oracle) {
        RC_ASSERT(qf.contains(k));
        RC_ASSERT(qf.count(k) >= cnt);
    }
}

// ============================================================================
// 3. QuotientFilter: Merge Additivity & Wrap-Around Preservation
// ============================================================================

RC_GTEST_PROP(QuotientFilterPBT, MergePreservesMultisetUnion,
              (const std::vector<std::uint64_t>& keys1, const std::vector<std::uint64_t>& keys2)) {
    const auto q = static_cast<std::size_t>(*rc::gen::inRange(3, 7));
    QuotientFilter<std::uint64_t, 12> qf1(q);
    QuotientFilter<std::uint64_t, 12> qf2(q);

    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::size_t total_slots = 0;

    for (std::uint64_t k : keys1) {
        if (qf1.insert(k)) {
            ++oracle[k];
            ++total_slots;
        }
    }
    for (std::uint64_t k : keys2) {
        if (qf2.insert(k)) {
            ++oracle[k];
            ++total_slots;
        }
    }

    qf1.merge(qf2);
    RC_ASSERT(qf1.occupied_slots() == total_slots);
    for (const auto& [k, cnt] : oracle) {
        RC_ASSERT(qf1.contains(k));
        RC_ASSERT(qf1.count(k) >= cnt);
    }
}

// ============================================================================
// 4. CountingQuotientFilter: Interleaved Bulk Insert / Decrement Oracle
// ============================================================================

RC_GTEST_PROP(QuotientFilterPBT, CQFInterleavedInsertRemoveOracle, ()) {
    const auto q = static_cast<std::size_t>(*rc::gen::inRange(5, 9)); // 32..256 slots
    const auto op_count = static_cast<std::size_t>(*rc::gen::inRange(1, 150));
    const auto key_domain = static_cast<std::uint64_t>(*rc::gen::inRange(4, 48));

    CountingQuotientFilter<std::uint64_t, 8> cqf(q);
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::uint64_t expected_total = 0ULL;

    for (std::size_t step = 0; step < op_count; ++step) {
        const auto action = *rc::gen::inRange(0, 3);
        if (action < 2 || oracle.empty()) {
            const auto key =
                static_cast<std::uint64_t>(*rc::gen::inRange<std::uint64_t>(0, key_domain));
            const auto magnitude_kind = *rc::gen::inRange(0, 4);
            std::uint64_t cnt = 1ULL;
            if (magnitude_kind == 1) {
                cnt = static_cast<std::uint64_t>(*rc::gen::inRange(2, 10));
            } else if (magnitude_kind == 2) {
                cnt = static_cast<std::uint64_t>(*rc::gen::inRange(10, 500));
            } else if (magnitude_kind == 3) {
                cnt = static_cast<std::uint64_t>(*rc::gen::inRange(500, 100000));
            }
            if (cqf.insert(key, cnt)) {
                oracle[key] += cnt;
                expected_total += cnt;
            }
        } else {
            const auto idx =
                static_cast<std::size_t>(*rc::gen::inRange<std::size_t>(0, oracle.size()));
            auto it = oracle.begin();
            std::advance(it, static_cast<std::ptrdiff_t>(idx));
            const std::uint64_t key = it->first;
            const std::uint64_t stored = it->second;
            const auto dec =
                static_cast<std::uint64_t>(*rc::gen::inRange<std::uint64_t>(1ULL, stored + 1ULL));
            RC_ASSERT(cqf.remove(key, dec));
            expected_total -= dec;
            if (dec >= stored) {
                oracle.erase(it);
            } else {
                it->second -= dec;
            }
        }

        RC_ASSERT(cqf.total_count() == expected_total);
        for (const auto& [k, cnt] : oracle) {
            RC_ASSERT(cqf.contains(k));
            RC_ASSERT(cqf.count(k) >= cnt);
        }
    }

    // Drain every remaining entry
    for (const auto& [k, cnt] : oracle) {
        RC_ASSERT(cqf.remove(k, cnt));
    }
    RC_ASSERT(cqf.occupied_slots() == 0U);
    RC_ASSERT(cqf.distinct_elements() == 0U);
    RC_ASSERT(cqf.total_count() == 0U);
}

// ============================================================================
// 5. CountingQuotientFilter: Resize and Merge Frequency Preservation
// ============================================================================

RC_GTEST_PROP(QuotientFilterPBT, CQFResizeAndMergeInvariants, ()) {
    const auto q = static_cast<std::size_t>(*rc::gen::inRange(5, 8));
    const auto n1 = static_cast<std::size_t>(*rc::gen::inRange(0, 40));
    const auto n2 = static_cast<std::size_t>(*rc::gen::inRange(0, 40));

    CountingQuotientFilter<std::uint64_t, 12> cqf1(q);
    CountingQuotientFilter<std::uint64_t, 12> cqf2(q);
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;

    for (std::size_t i = 0; i < n1; ++i) {
        const auto k = static_cast<std::uint64_t>(*rc::gen::inRange(0, 32));
        const auto c = static_cast<std::uint64_t>(*rc::gen::inRange(1, 5000));
        if (cqf1.insert(k, c)) {
            oracle[k] += c;
        }
    }
    for (std::size_t i = 0; i < n2; ++i) {
        const auto k = static_cast<std::uint64_t>(*rc::gen::inRange(0, 32));
        const auto c = static_cast<std::uint64_t>(*rc::gen::inRange(1, 5000));
        if (cqf2.insert(k, c)) {
            oracle[k] += c;
        }
    }

    cqf1.merge(cqf2);
    for (const auto& [k, cnt] : oracle) {
        RC_ASSERT(cqf1.contains(k));
        RC_ASSERT(cqf1.count(k) >= cnt);
    }

    const std::size_t cur_q = cqf1.quotient_bits();
    if (cqf1.remainder_bits() >= 4U) {
        cqf1.resize(cur_q + 2U);
        for (const auto& [k, cnt] : oracle) {
            RC_ASSERT(cqf1.contains(k));
            RC_ASSERT(cqf1.count(k) >= cnt);
        }
    }
}

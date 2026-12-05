#include "algoat/sketches/quotient_filter.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// Slice 1: Bit Primitives (BMI2 & Broadword Select) and QF Construction
// ============================================================================

TEST(QuotientFilterBitOpsTest, Select64EdgeCasesAndEquivalence) {
    // Zero word: every rank returns 64
    for (std::uint32_t k = 0; k <= 65; ++k) {
        EXPECT_EQ(detail::select64_broadword(0ULL, k), 64U);
        EXPECT_EQ(detail::select64(0ULL, k), 64U);
    }

    // All-ones word: rank k returns k for k < 64, else 64
    for (std::uint32_t k = 0; k < 64; ++k) {
        EXPECT_EQ(detail::select64_broadword(~0ULL, k), k);
        EXPECT_EQ(detail::select64(~0ULL, k), k);
    }
    EXPECT_EQ(detail::select64_broadword(~0ULL, 64U), 64U);
    EXPECT_EQ(detail::select64(~0ULL, 64U), 64U);
    EXPECT_EQ(detail::select64(~0ULL, 100U), 64U);

    // Single-bit words across all 64 positions
    for (std::uint32_t bit = 0; bit < 64; ++bit) {
        const std::uint64_t w = 1ULL << bit;
        EXPECT_EQ(detail::select64_broadword(w, 0U), bit);
        EXPECT_EQ(detail::select64(w, 0U), bit);
        EXPECT_EQ(detail::select64_broadword(w, 1U), 64U);
        EXPECT_EQ(detail::select64(w, 1U), 64U);
    }

    // Randomized equivalence between BMI2 path and broadword fallback
    std::mt19937_64 rng(0xCAFEBABE12345678ULL);
    for (int iter = 0; iter < 500; ++iter) {
        const std::uint64_t w = rng();
        const std::uint32_t pop = static_cast<std::uint32_t>(std::popcount(w));
        std::uint32_t seen = 0;
        for (std::uint32_t bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) {
                EXPECT_EQ(detail::select64_broadword(w, seen), bit);
                EXPECT_EQ(detail::select64(w, seen), bit);
                ++seen;
            }
        }
        EXPECT_EQ(detail::select64_broadword(w, pop), 64U);
        EXPECT_EQ(detail::select64(w, pop), 64U);
    }
}

TEST(QuotientFilterBitOpsTest, Bitrank64AllPositions) {
    const std::uint64_t w = 0x8000000000000001ULL; // bits 0 and 63 set
    EXPECT_EQ(detail::bitrank64(w, 0U), 1U);
    EXPECT_EQ(detail::bitrank64(w, 62U), 1U);
    EXPECT_EQ(detail::bitrank64(w, 63U), 2U);
    EXPECT_EQ(detail::bitrank64(~0ULL, 0U), 1U);
    EXPECT_EQ(detail::bitrank64(~0ULL, 63U), 64U);
    EXPECT_EQ(detail::bitrank64(0ULL, 63U), 0U);
}

TEST(QuotientFilterTest, ConstructionSizingAndValidation) {
    QuotientFilter<std::uint64_t, 8> qf(10); // 1024 slots = 16 blocks
    EXPECT_EQ(qf.quotient_bits(), 10U);
    EXPECT_EQ(qf.remainder_bits(), 8U);
    EXPECT_EQ(qf.capacity(), 1024U);
    EXPECT_EQ(qf.occupied_slots(), 0U);
    EXPECT_DOUBLE_EQ(qf.load_factor(), 0.0);
    EXPECT_GT(qf.size_in_bytes(), 0U);
    EXPECT_EQ(qf.size_in_bytes() % 64U, 0U);

    // Sub-block capacity (q_bits < 6) still allocates 1 aligned block
    QuotientFilter<std::uint64_t, 8> small_qf(4);
    EXPECT_EQ(small_qf.capacity(), 16U);
    EXPECT_DOUBLE_EQ(small_qf.load_factor(), 0.0);
    EXPECT_GT(small_qf.size_in_bytes(), 0U);

    // Invalid quotient_bits must throw std::invalid_argument (including SIZE_MAX overflow guard)
    EXPECT_THROW((QuotientFilter<std::uint64_t, 8>(0)), std::invalid_argument);
    EXPECT_THROW((QuotientFilter<std::uint64_t, 8>(57)), std::invalid_argument);  // 57 + 8 > 64
    EXPECT_THROW((QuotientFilter<std::uint64_t, 16>(49)), std::invalid_argument); // 49 + 16 > 64
    EXPECT_THROW((QuotientFilter<std::uint64_t, 8>(std::numeric_limits<std::size_t>::max())),
                 std::invalid_argument);
}

namespace {

// Exact inverse of algoat::sketches::detail::splitmix64 so tests can deterministically
// construct uint64_t keys with any target (quotient, remainder) fingerprint.
constexpr std::uint64_t invert_splitmix64(std::uint64_t z) noexcept {
    // Inverse of z ^= z >> 31
    z ^= (z >> 31) ^ (z >> 62);
    // Inverse of z *= 0x94d049bb133111ebULL (mod 2^64)
    z *= 0x319642b2d24d8ec3ULL;
    // Inverse of z ^= z >> 27
    z ^= (z >> 27) ^ (z >> 54);
    // Inverse of z *= 0xbf58476d1ce4e5b9ULL (mod 2^64)
    z *= 0x96de1b173f119089ULL;
    // Inverse of z ^= z >> 30
    z ^= (z >> 30) ^ (z >> 60);
    return z;
}

constexpr std::uint64_t make_key_for_fp(std::size_t q_bits, std::size_t r_bits, std::uint64_t fq,
                                        std::uint64_t fr, std::uint64_t low_salt = 0) noexcept {
    const std::size_t p_bits = q_bits + r_bits;
    const std::uint64_t fp = (fq << r_bits) | fr;
    const std::uint64_t target_hash =
        (p_bits == 64U) ? fp
                        : ((fp << (64U - p_bits)) | (low_salt & ((1ULL << (64U - p_bits)) - 1ULL)));
    return invert_splitmix64(target_hash);
}

} // namespace

// ============================================================================
// Slice 2: QuotientFilter Insert, Contains, Count, Wrap-Around & Full Table
// ============================================================================

TEST(QuotientFilterTest, BasicInsertContainsCount) {
    QuotientFilter<std::string, 8> qf(8);
    EXPECT_FALSE(qf.contains("alpha"));
    EXPECT_EQ(qf.count("alpha"), 0U);

    EXPECT_TRUE(qf.insert("alpha"));
    EXPECT_TRUE(qf.contains("alpha"));
    EXPECT_EQ(qf.count("alpha"), 1U);
    EXPECT_EQ(qf.occupied_slots(), 1U);

    EXPECT_TRUE(qf.insert("alpha"));
    EXPECT_EQ(qf.count("alpha"), 2U);
    EXPECT_EQ(qf.occupied_slots(), 2U);

    EXPECT_TRUE(qf.insert("beta"));
    EXPECT_TRUE(qf.contains("beta"));
    EXPECT_EQ(qf.count("beta"), 1U);
    EXPECT_FALSE(qf.contains("gamma"));

    const std::string alpha = "alpha";
    static_assert(noexcept(qf.insert(alpha)));
    static_assert(noexcept(qf.remove(alpha)));
    static_assert(noexcept(qf.contains(alpha)));
    static_assert(noexcept(qf.count(alpha)));
    static_assert(noexcept(qf.load_factor()));
    static_assert(noexcept(qf.size_in_bytes()));
}

TEST(QuotientFilterTest, DeterministicWrapAroundAndClusterOrdering) {
    // q = 4 -> 16 slots [0..15]; pack a cluster starting at slot 14 that wraps into 0, 1, 2
    constexpr std::size_t q = 4;
    constexpr std::size_t r = 8;
    QuotientFilter<std::uint64_t, r> qf(q);

    const std::vector<std::pair<std::uint64_t, std::uint64_t>> fps = {
        {14, 50}, {14, 10}, {14, 30}, {15, 200}, {15, 5}, {0, 99}, {0, 1}, {1, 42}};
    std::vector<std::uint64_t> keys;
    for (std::size_t i = 0; i < fps.size(); ++i) {
        const auto k = make_key_for_fp(q, r, fps[i].first, fps[i].second, i);
        keys.push_back(k);
        ASSERT_TRUE(qf.insert(k));
    }

    EXPECT_EQ(qf.occupied_slots(), fps.size());
    for (std::uint64_t k : keys) {
        EXPECT_TRUE(qf.contains(k));
        EXPECT_EQ(qf.count(k), 1U);
    }

    // Absent remainder in occupied wrapped quotient 0 must return false
    const auto absent_mid = make_key_for_fp(q, r, 0, 50);
    EXPECT_FALSE(qf.contains(absent_mid));
    EXPECT_EQ(qf.count(absent_mid), 0U);
}

TEST(QuotientFilterTest, FullTableRejectsAndPreservesZeroFalseNegatives) {
    constexpr std::size_t q = 5; // 32 slots
    QuotientFilter<std::uint64_t, 12> qf(q);

    for (std::uint64_t i = 0; i < 32; ++i) {
        ASSERT_TRUE(qf.insert(i + 100));
    }
    EXPECT_EQ(qf.occupied_slots(), 32U);
    EXPECT_DOUBLE_EQ(qf.load_factor(), 1.0);

    // Table is 100% full: next insert must return false without mutating state
    EXPECT_FALSE(qf.insert(999999ULL));
    EXPECT_EQ(qf.occupied_slots(), 32U);

    // Zero false negatives even at 100% load factor
    for (std::uint64_t i = 0; i < 32; ++i) {
        EXPECT_TRUE(qf.contains(i + 100));
        EXPECT_GE(qf.count(i + 100), 1U);
    }
}

TEST(QuotientFilterTest, MultiBlockHighLoadFactorZeroFalseNegatives) {
    constexpr std::size_t q = 10; // 1024 slots across 16 blocks
    QuotientFilter<std::uint64_t, 16> qf(q);

    constexpr std::size_t kCount = 950; // ~92.8% load factor
    for (std::uint64_t i = 0; i < kCount; ++i) {
        ASSERT_TRUE(qf.insert(i * 17ULL + 3ULL));
    }
    EXPECT_EQ(qf.occupied_slots(), kCount);
    EXPECT_GT(qf.load_factor(), 0.92);

    for (std::uint64_t i = 0; i < kCount; ++i) {
        EXPECT_TRUE(qf.contains(i * 17ULL + 3ULL));
    }
}

// ============================================================================
// Slice 3: QuotientFilter Dynamic Deletion, Multi-Cluster Splits & Wrap-Around
// ============================================================================

TEST(QuotientFilterTest, RemoveBasicAndDuplicates) {
    QuotientFilter<std::string, 8> qf(8);
    EXPECT_FALSE(qf.remove("missing"));

    ASSERT_TRUE(qf.insert("cat"));
    ASSERT_TRUE(qf.insert("cat"));
    ASSERT_TRUE(qf.insert("dog"));
    EXPECT_EQ(qf.count("cat"), 2U);
    EXPECT_EQ(qf.occupied_slots(), 3U);

    EXPECT_TRUE(qf.remove("cat"));
    EXPECT_TRUE(qf.contains("cat"));
    EXPECT_EQ(qf.count("cat"), 1U);
    EXPECT_EQ(qf.occupied_slots(), 2U);

    EXPECT_TRUE(qf.remove("cat"));
    EXPECT_FALSE(qf.contains("cat"));
    EXPECT_EQ(qf.count("cat"), 0U);
    EXPECT_FALSE(qf.remove("cat"));

    EXPECT_TRUE(qf.contains("dog"));
    EXPECT_TRUE(qf.remove("dog"));
    EXPECT_FALSE(qf.contains("dog"));
    EXPECT_EQ(qf.occupied_slots(), 0U);
    EXPECT_DOUBLE_EQ(qf.load_factor(), 0.0);
}

TEST(QuotientFilterTest, RemoveRunHeadAndMultiClusterSplit) {
    // Cluster at q=2 with two elements (2, 10) and (2, 20), displacing runs at q=3, q=4, q=5.
    // Removing the run head (2, 10) must promote (2, 20) to head AND split q=3, q=4, q=5
    // back into independent unshifted clusters in a single pass.
    constexpr std::size_t q = 4;
    constexpr std::size_t r = 8;
    QuotientFilter<std::uint64_t, r> qf(q);

    const auto k2a = make_key_for_fp(q, r, 2, 10, 1);
    const auto k2b = make_key_for_fp(q, r, 2, 20, 2);
    const auto k3 = make_key_for_fp(q, r, 3, 30, 3);
    const auto k4 = make_key_for_fp(q, r, 4, 40, 4);
    const auto k5 = make_key_for_fp(q, r, 5, 50, 5);

    ASSERT_TRUE(qf.insert(k2a));
    ASSERT_TRUE(qf.insert(k2b));
    ASSERT_TRUE(qf.insert(k3));
    ASSERT_TRUE(qf.insert(k4));
    ASSERT_TRUE(qf.insert(k5));

    // Delete head of run 2
    EXPECT_TRUE(qf.remove(k2a));
    EXPECT_FALSE(qf.contains(k2a));
    EXPECT_TRUE(qf.contains(k2b));
    EXPECT_TRUE(qf.contains(k3));
    EXPECT_TRUE(qf.contains(k4));
    EXPECT_TRUE(qf.contains(k5));
    EXPECT_EQ(qf.occupied_slots(), 4U);

    // Delete remaining in arbitrary order
    EXPECT_TRUE(qf.remove(k4));
    EXPECT_FALSE(qf.contains(k4));
    EXPECT_TRUE(qf.contains(k2b));
    EXPECT_TRUE(qf.contains(k3));
    EXPECT_TRUE(qf.contains(k5));

    EXPECT_TRUE(qf.remove(k2b));
    EXPECT_TRUE(qf.remove(k5));
    EXPECT_TRUE(qf.remove(k3));
    EXPECT_EQ(qf.occupied_slots(), 0U);
}

TEST(QuotientFilterTest, RemoveFromFullTableAndWrappedCluster) {
    constexpr std::size_t q = 4; // 16 slots
    constexpr std::size_t r = 8;
    QuotientFilter<std::uint64_t, r> qf(q);

    // Pack all 16 slots starting around slot 13 so the cluster wraps completely across 15 -> 0
    std::vector<std::uint64_t> keys;
    for (std::uint64_t i = 0; i < 16; ++i) {
        const std::uint64_t fq = (13 + (i / 2)) & 15U;
        const std::uint64_t fr = (i * 13 + 7) & 0xFFU;
        const auto k = make_key_for_fp(q, r, fq, fr, i);
        keys.push_back(k);
        ASSERT_TRUE(qf.insert(k));
    }
    EXPECT_EQ(qf.occupied_slots(), 16U);

    // Delete every key one by one, checking zero false negatives for all remaining keys
    for (std::size_t i = 0; i < keys.size(); ++i) {
        ASSERT_TRUE(qf.remove(keys[i])) << "Failed removing index " << i;
        EXPECT_EQ(qf.occupied_slots(), keys.size() - i - 1U);
        for (std::size_t j = i + 1; j < keys.size(); ++j) {
            ASSERT_TRUE(qf.contains(keys[j]))
                << "False negative for key " << j << " after removing key " << i;
        }
    }
    EXPECT_EQ(qf.occupied_slots(), 0U);
    for (std::uint64_t k : keys) {
        EXPECT_FALSE(qf.contains(k));
    }
}

// ============================================================================
// Slice 4: QuotientFilter Dynamic Resizing, Streaming Merge & FPR Bounds
// ============================================================================

TEST(QuotientFilterTest, ResizeDoublingPreservesAllKeysAndCounts) {
    constexpr std::size_t q = 4; // 16 slots
    constexpr std::size_t r = 8;
    QuotientFilter<std::uint64_t, r> qf(q);

    // Fill 100% including a wrapped cluster across 15 -> 0 and a duplicate key
    std::vector<std::uint64_t> keys;
    for (std::uint64_t i = 0; i < 14; ++i) {
        const std::uint64_t fq = (14 + (i / 2)) & 15U;
        const std::uint64_t fr = (i * 17 + 3) & 0xFFU;
        const auto k = make_key_for_fp(q, r, fq, fr, i);
        keys.push_back(k);
        ASSERT_TRUE(qf.insert(k));
    }
    const auto dup_key = keys[0];
    ASSERT_TRUE(qf.insert(dup_key));
    ASSERT_TRUE(qf.insert(dup_key));
    ASSERT_EQ(qf.occupied_slots(), 16U);

    // Double capacity: q = 4 -> 5 (32 slots, r = 8 -> 7)
    qf.resize(5);
    EXPECT_EQ(qf.quotient_bits(), 5U);
    EXPECT_EQ(qf.remainder_bits(), 7U);
    EXPECT_EQ(qf.capacity(), 32U);
    EXPECT_EQ(qf.occupied_slots(), 16U);
    EXPECT_DOUBLE_EQ(qf.load_factor(), 0.5);

    for (std::uint64_t k : keys) {
        EXPECT_TRUE(qf.contains(k));
    }
    EXPECT_EQ(qf.count(dup_key), 3U);

    // Multi-step resize: q = 5 -> 7 (128 slots, r = 7 -> 5)
    qf.resize(7);
    EXPECT_EQ(qf.quotient_bits(), 7U);
    EXPECT_EQ(qf.remainder_bits(), 5U);
    EXPECT_EQ(qf.capacity(), 128U);
    EXPECT_EQ(qf.occupied_slots(), 16U);

    for (std::uint64_t k : keys) {
        EXPECT_TRUE(qf.contains(k));
    }
    EXPECT_EQ(qf.count(dup_key), 3U);

    // Inserting new items and deleting pre-resize items must work seamlessly
    EXPECT_TRUE(qf.insert(0xDEADBEEFULL));
    EXPECT_TRUE(qf.contains(0xDEADBEEFULL));
    EXPECT_TRUE(qf.remove(dup_key));
    EXPECT_EQ(qf.count(dup_key), 2U);

    // Invalid resizes must throw without mutating existing state
    EXPECT_THROW(qf.resize(0), std::invalid_argument);
    EXPECT_THROW(qf.resize(12), std::invalid_argument); // would leave r_bits == 0
    EXPECT_EQ(qf.quotient_bits(), 7U);
    EXPECT_TRUE(qf.contains(0xDEADBEEFULL));
}

TEST(QuotientFilterTest, MergeDisjointOverlappingSelfAndOverflow) {
    // 1. Disjoint + overlapping merge within same capacity
    QuotientFilter<std::uint64_t, 12> qf1(9); // 512 slots
    QuotientFilter<std::uint64_t, 12> qf2(9);

    for (std::uint64_t i = 0; i < 150; ++i) {
        ASSERT_TRUE(qf1.insert(i));
    }
    for (std::uint64_t i = 100; i < 250; ++i) {
        ASSERT_TRUE(qf2.insert(i));
    }

    qf1.merge(qf2);
    EXPECT_EQ(qf1.quotient_bits(), 9U);
    EXPECT_EQ(qf1.occupied_slots(), 300U);

    for (std::uint64_t i = 0; i < 250; ++i) {
        EXPECT_TRUE(qf1.contains(i));
        const std::uint64_t expected_min = (i >= 100 && i < 150) ? 2U : 1U;
        EXPECT_GE(qf1.count(i), expected_min);
    }

    // 2. Empty merge (no-op)
    QuotientFilter<std::uint64_t, 12> empty_qf(9);
    qf1.merge(empty_qf);
    EXPECT_EQ(qf1.occupied_slots(), 300U);
    empty_qf.merge(qf2);
    EXPECT_EQ(empty_qf.occupied_slots(), 150U);
    for (std::uint64_t i = 100; i < 250; ++i) {
        EXPECT_TRUE(empty_qf.contains(i));
    }

    // 3. Self-merge doubles counts safely
    QuotientFilter<std::uint64_t, 12> self_qf(8); // 256 slots
    for (std::uint64_t i = 0; i < 50; ++i) {
        ASSERT_TRUE(self_qf.insert(i * 11ULL));
    }
    self_qf.merge(self_qf);
    EXPECT_EQ(self_qf.occupied_slots(), 100U);
    for (std::uint64_t i = 0; i < 50; ++i) {
        EXPECT_GE(self_qf.count(i * 11ULL), 2U);
    }

    // 4. Overflow merge automatically doubles capacity without losing items
    QuotientFilter<std::uint64_t, 8> big1(5); // 32 slots
    QuotientFilter<std::uint64_t, 8> big2(5); // 32 slots
    for (std::uint64_t i = 0; i < 24; ++i) {
        ASSERT_TRUE(big1.insert(i));
        ASSERT_TRUE(big2.insert(i + 1000));
    }
    big1.merge(big2); // 48 items > 32 slots -> expands to q=6 (64 slots)
    EXPECT_EQ(big1.quotient_bits(), 6U);
    EXPECT_EQ(big1.remainder_bits(), 7U);
    EXPECT_EQ(big1.occupied_slots(), 48U);
    for (std::uint64_t i = 0; i < 24; ++i) {
        EXPECT_TRUE(big1.contains(i));
        EXPECT_TRUE(big1.contains(i + 1000));
    }

    // 5. Mismatched dimensions throw std::invalid_argument
    QuotientFilter<std::uint64_t, 8> mismatch_qf(7);
    EXPECT_THROW(big1.merge(mismatch_qf), std::invalid_argument);

    // 6. Adversarial wrapped-tail collision during merge: entries at q=15 colliding into q=0,2
    constexpr std::size_t q_wrap = 4; // 16 slots
    constexpr std::size_t r_wrap = 8;
    QuotientFilter<std::uint64_t, r_wrap> w1(q_wrap);
    QuotientFilter<std::uint64_t, r_wrap> w2(q_wrap);
    std::vector<std::uint64_t> w_keys;
    const auto k_slot0 = make_key_for_fp(q_wrap, r_wrap, 0, 11, 1);
    const auto k_slot2 = make_key_for_fp(q_wrap, r_wrap, 2, 22, 2);
    ASSERT_TRUE(w1.insert(k_slot0));
    ASSERT_TRUE(w2.insert(k_slot2));
    w_keys.push_back(k_slot0);
    w_keys.push_back(k_slot2);
    for (std::uint64_t i = 0; i < 6; ++i) {
        const auto ka = make_key_for_fp(q_wrap, r_wrap, 15, 10 + i * 2, i + 10);
        const auto kb = make_key_for_fp(q_wrap, r_wrap, 15, 11 + i * 2, i + 20);
        ASSERT_TRUE(w1.insert(ka));
        ASSERT_TRUE(w2.insert(kb));
        w_keys.push_back(ka);
        w_keys.push_back(kb);
    }
    w1.merge(w2); // 14 items in 16 slots: wrapped tail of length 12 collides across slots 0 and 2
    EXPECT_EQ(w1.occupied_slots(), w_keys.size());
    for (std::uint64_t k : w_keys) {
        EXPECT_TRUE(w1.contains(k));
        EXPECT_EQ(w1.count(k), 1U);
    }
    for (std::uint64_t k : w_keys) {
        EXPECT_TRUE(w1.remove(k));
    }
    EXPECT_EQ(w1.occupied_slots(), 0U);
}

TEST(QuotientFilterTest, EmpiricalFPRStrictlyWithinBound) {
    // r = 8 -> 2^-8 = 1/256 ~= 0.00390625; at alpha = 0.75, theoretical FPR ~= 0.00293
    {
        constexpr std::size_t q = 14;    // 16384 slots
        constexpr std::size_t n = 12288; // alpha = 0.75
        QuotientFilter<std::uint64_t, 8> qf(q);
        for (std::uint64_t i = 0; i < n; ++i) {
            ASSERT_TRUE(qf.insert(i * 2ULL));
        }
        for (std::uint64_t i = 0; i < n; ++i) {
            ASSERT_TRUE(qf.contains(i * 2ULL)); // Zero false negatives
        }

        constexpr std::size_t kQueries = 200000;
        std::size_t fps = 0;
        for (std::uint64_t i = 0; i < kQueries; ++i) {
            if (qf.contains(i * 2ULL + 1ULL)) {
                ++fps;
            }
        }
        const double empirical_fpr = static_cast<double>(fps) / static_cast<double>(kQueries);
        EXPECT_LE(empirical_fpr, 1.0 / 256.0);
    }

    // r = 12 -> 2^-12 = 1/4096 ~= 0.00024414
    {
        constexpr std::size_t q = 14;
        constexpr std::size_t n = 12288;
        QuotientFilter<std::uint64_t, 12> qf(q);
        for (std::uint64_t i = 0; i < n; ++i) {
            ASSERT_TRUE(qf.insert(i * 2ULL));
        }
        constexpr std::size_t kQueries = 200000;
        std::size_t fps = 0;
        for (std::uint64_t i = 0; i < kQueries; ++i) {
            if (qf.contains(i * 2ULL + 1ULL)) {
                ++fps;
            }
        }
        const double empirical_fpr = static_cast<double>(fps) / static_cast<double>(kQueries);
        EXPECT_LE(empirical_fpr, 1.0 / 4096.0);
    }
}

// ============================================================================
// Slice 5: CountingQuotientFilter (CQF) Inline Counters, Insert & Count
// ============================================================================

TEST(CountingQuotientFilterTest, ConstructionSizingAndValidation) {
    CountingQuotientFilter<std::uint64_t, 8> cqf(10);
    EXPECT_EQ(cqf.quotient_bits(), 10U);
    EXPECT_EQ(cqf.remainder_bits(), 8U);
    EXPECT_EQ(cqf.capacity(), 1024U);
    EXPECT_EQ(cqf.occupied_slots(), 0U);
    EXPECT_EQ(cqf.distinct_elements(), 0U);
    EXPECT_EQ(cqf.total_count(), 0U);
    EXPECT_DOUBLE_EQ(cqf.load_factor(), 0.0);
    EXPECT_GT(cqf.size_in_bytes(), 0U);
    EXPECT_EQ(cqf.size_in_bytes() % 64U, 0U);

    EXPECT_THROW((CountingQuotientFilter<std::uint64_t, 8>(0)), std::invalid_argument);
    EXPECT_THROW((CountingQuotientFilter<std::uint64_t, 8>(57)), std::invalid_argument);
    EXPECT_THROW(
        (CountingQuotientFilter<std::uint64_t, 8>(std::numeric_limits<std::size_t>::max())),
        std::invalid_argument);

    const std::uint64_t probe_key = 7ULL;
    static_assert(noexcept(cqf.insert(probe_key)));
    static_assert(noexcept(cqf.remove(probe_key)));
    static_assert(noexcept(cqf.contains(probe_key)));
    static_assert(noexcept(cqf.count(probe_key)));
}

TEST(CountingQuotientFilterTest, InlineCounterBoundaryCountsZeroAndNonZeroRemainders) {
    // Exhaustively test r = 2 (minimum counter width: base 2 for rem > 0, base 3 for rem == 0)
    // with all four remainders {0, 1, 2, 3} sharing the SAME run!
    constexpr std::size_t q = 8; // 256 slots (plenty of room even for 67-slot UINT64_MAX counter)
    constexpr std::size_t r = 2;
    CountingQuotientFilter<std::uint64_t, r> cqf(q);

    const auto k0 = make_key_for_fp(q, r, 5, 0, 1);
    const auto k1 = make_key_for_fp(q, r, 5, 1, 2);
    const auto k2 = make_key_for_fp(q, r, 5, 2, 3);
    const auto k3 = make_key_for_fp(q, r, 5, 3, 4);

    // Increment each key one by one through 1..40, verifying all four counts simultaneously
    for (std::uint64_t step = 1; step <= 40; ++step) {
        ASSERT_TRUE(cqf.insert(k0));
        ASSERT_TRUE(cqf.insert(k1));
        ASSERT_TRUE(cqf.insert(k2));
        ASSERT_TRUE(cqf.insert(k3));
        EXPECT_EQ(cqf.count(k0), step);
        EXPECT_EQ(cqf.count(k1), step);
        EXPECT_EQ(cqf.count(k2), step);
        EXPECT_EQ(cqf.count(k3), step);
    }

    // Test large bulk counts including UINT64_MAX saturation
    CountingQuotientFilter<std::uint64_t, 8> cqf8(8);
    const auto z_key = make_key_for_fp(8, 8, 10, 0, 1);
    const auto nz_key = make_key_for_fp(8, 8, 10, 1, 2);
    const auto max_rem_key = make_key_for_fp(8, 8, 10, 255, 3);

    ASSERT_TRUE(cqf8.insert(z_key, 123456789ULL));
    ASSERT_TRUE(cqf8.insert(nz_key, 987654321ULL));
    ASSERT_TRUE(cqf8.insert(max_rem_key, std::numeric_limits<std::uint64_t>::max() - 5ULL));

    EXPECT_EQ(cqf8.count(z_key), 123456789ULL);
    EXPECT_EQ(cqf8.count(nz_key), 987654321ULL);
    EXPECT_EQ(cqf8.count(max_rem_key), std::numeric_limits<std::uint64_t>::max() - 5ULL);

    // Saturating add past UINT64_MAX must not wrap around
    ASSERT_TRUE(cqf8.insert(max_rem_key, 100ULL));
    EXPECT_EQ(cqf8.count(max_rem_key), std::numeric_limits<std::uint64_t>::max());
}

TEST(CountingQuotientFilterTest, ZipfianHeavyHitterCompactness) {
    // Tiny 64-slot filter storing a 1,000,000 heavy hitter + 3 medium hitters + 20 singleton tails
    CountingQuotientFilter<std::string, 8> cqf(6);
    ASSERT_TRUE(cqf.insert("heavy_hitter", 1000000ULL));
    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(cqf.insert("mid_" + std::to_string(i), 1000ULL));
    }
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(cqf.insert("tail_" + std::to_string(i), 1ULL));
    }

    EXPECT_EQ(cqf.count("heavy_hitter"), 1000000ULL);
    EXPECT_LE(cqf.occupied_slots(), 45U); // O(log c) slots for 1,003,020 total occurrences
    for (int i = 0; i < 3; ++i) {
        EXPECT_GE(cqf.count("mid_" + std::to_string(i)), 1000ULL);
    }
    for (int i = 0; i < 20; ++i) {
        EXPECT_GE(cqf.count("tail_" + std::to_string(i)), 1ULL);
    }
    EXPECT_EQ(cqf.total_count(), 1003020ULL);
}

TEST(CountingQuotientFilterTest, HighLoadFactor95Percent) {
    constexpr std::size_t q = 12;   // 4096 slots
    constexpr std::size_t n = 3891; // 95.0% load factor
    CountingQuotientFilter<std::uint64_t, 12> cqf(q);

    for (std::uint64_t i = 0; i < n; ++i) {
        ASSERT_TRUE(cqf.insert(i * 13ULL + 5ULL));
    }
    EXPECT_GE(cqf.load_factor(), 0.94);

    for (std::uint64_t i = 0; i < n; ++i) {
        ASSERT_TRUE(cqf.contains(i * 13ULL + 5ULL));
        ASSERT_GE(cqf.count(i * 13ULL + 5ULL), 1U);
    }
}

// ============================================================================
// Slice 6: CountingQuotientFilter Remove/Decrement, Resize, Merge & FPR
// ============================================================================

TEST(CountingQuotientFilterTest, RemoveDecrementShrinkAndFullDelete) {
    CountingQuotientFilter<std::uint64_t, 8> cqf(8); // 256 slots across 4 blocks
    EXPECT_FALSE(cqf.remove(42ULL));

    // Place a cluster across block boundary 63 -> 64 to exercise downstream block offset repair
    const auto k62 = make_key_for_fp(8, 8, 62, 10, 1);
    const auto k63a = make_key_for_fp(8, 8, 63, 0, 2);
    const auto k63b = make_key_for_fp(8, 8, 63, 50, 3);
    const auto k64 = make_key_for_fp(8, 8, 64, 90, 4);
    const auto k65 = make_key_for_fp(8, 8, 65, 120, 5);

    ASSERT_TRUE(cqf.insert(k62, 5000ULL));
    ASSERT_TRUE(cqf.insert(k63a, 10000ULL));
    ASSERT_TRUE(cqf.insert(k63b, 5ULL));
    ASSERT_TRUE(cqf.insert(k64, 300ULL));
    ASSERT_TRUE(cqf.insert(k65, 1ULL));

    EXPECT_FALSE(cqf.remove(k62, 0ULL));
    EXPECT_EQ(cqf.count(k62), 5000ULL);

    // Shrink extended counter across slot-count thresholds: 10000 -> 3 -> 1 -> 0
    EXPECT_TRUE(cqf.remove(k63a, 9997ULL));
    EXPECT_EQ(cqf.count(k63a), 3ULL);
    EXPECT_EQ(cqf.count(k62), 5000ULL);
    EXPECT_EQ(cqf.count(k63b), 5ULL);
    EXPECT_EQ(cqf.count(k64), 300ULL);
    EXPECT_EQ(cqf.count(k65), 1ULL);

    EXPECT_TRUE(cqf.remove(k63a, 2ULL));
    EXPECT_EQ(cqf.count(k63a), 1ULL);

    EXPECT_TRUE(cqf.remove(k63a, 1ULL));
    EXPECT_EQ(cqf.count(k63a), 0ULL);
    EXPECT_FALSE(cqf.contains(k63a));

    // Over-deletion must clamp total_count decrement to actual stored count (5, not 99999)
    const std::uint64_t before_total = cqf.total_count();
    EXPECT_TRUE(cqf.remove(k63b, 99999ULL));
    EXPECT_EQ(cqf.count(k63b), 0ULL);
    EXPECT_EQ(cqf.total_count(), before_total - 5ULL);

    // Remove remaining keys completely
    EXPECT_TRUE(cqf.remove(k64, 300ULL));
    EXPECT_TRUE(cqf.remove(k62, 5000ULL));
    EXPECT_TRUE(cqf.remove(k65, 1ULL));

    EXPECT_EQ(cqf.occupied_slots(), 0U);
    EXPECT_EQ(cqf.distinct_elements(), 0U);
    EXPECT_EQ(cqf.total_count(), 0U);
    EXPECT_DOUBLE_EQ(cqf.load_factor(), 0.0);
}

TEST(CountingQuotientFilterTest, ResizePreservesExactCountsWithoutRehashing) {
    CountingQuotientFilter<std::uint64_t, 8> cqf(6); // 64 slots
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> items = {
        {make_key_for_fp(6, 8, 0, 0, 1), 1ULL},    {make_key_for_fp(6, 8, 0, 1, 2), 2ULL},
        {make_key_for_fp(6, 8, 12, 0, 3), 3ULL},   {make_key_for_fp(6, 8, 12, 77, 4), 255ULL},
        {make_key_for_fp(6, 8, 63, 0, 5), 256ULL}, {make_key_for_fp(6, 8, 63, 200, 6), 100000ULL},
    };
    for (const auto& [k, c] : items) {
        ASSERT_TRUE(cqf.insert(k, c));
    }

    // Resize q = 6 -> 7 (r = 8 -> 7)
    cqf.resize(7);
    EXPECT_EQ(cqf.quotient_bits(), 7U);
    EXPECT_EQ(cqf.remainder_bits(), 7U);
    for (const auto& [k, c] : items) {
        EXPECT_EQ(cqf.count(k), c);
    }

    // Resize q = 7 -> 10 (r = 7 -> 4)
    cqf.resize(10);
    EXPECT_EQ(cqf.quotient_bits(), 10U);
    EXPECT_EQ(cqf.remainder_bits(), 4U);
    for (const auto& [k, c] : items) {
        EXPECT_EQ(cqf.count(k), c);
    }

    // Mutations after resize must work cleanly
    EXPECT_TRUE(cqf.remove(items.back().first, 50000ULL));
    EXPECT_EQ(cqf.count(items.back().first), 50000ULL);
    EXPECT_TRUE(cqf.insert(0x12345678ULL, 42ULL));
    EXPECT_EQ(cqf.count(0x12345678ULL), 42ULL);

    // Invalid resizes (leaving r < 2 or SIZE_MAX overflow) must throw without mutating state
    EXPECT_THROW(cqf.resize(0), std::invalid_argument);
    EXPECT_THROW(cqf.resize(13), std::invalid_argument); // p = 14 => r' = 1 < 2
    EXPECT_THROW(cqf.resize(std::numeric_limits<std::size_t>::max()), std::invalid_argument);
    EXPECT_EQ(cqf.quotient_bits(), 10U);
    EXPECT_EQ(cqf.count(0x12345678ULL), 42ULL);

    // 128-bit total_count accumulator must not underflow when sum exceeds UINT64_MAX then shrinks
    CountingQuotientFilter<std::uint64_t, 8> sat_cqf(8);
    const auto ka = make_key_for_fp(8, 8, 1, 10, 1);
    const auto kb = make_key_for_fp(8, 8, 2, 20, 2);
    const std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    ASSERT_TRUE(sat_cqf.insert(ka, kMax));
    ASSERT_TRUE(sat_cqf.insert(kb, 100ULL));
    EXPECT_EQ(sat_cqf.total_count(), kMax);
    EXPECT_TRUE(sat_cqf.remove(ka, kMax));
    EXPECT_EQ(sat_cqf.total_count(), 100ULL);
    EXPECT_TRUE(sat_cqf.remove(kb, 100ULL));
    EXPECT_EQ(sat_cqf.total_count(), 0ULL);
    EXPECT_EQ(sat_cqf.occupied_slots(), 0U);
}

TEST(CountingQuotientFilterTest, MergeSumsFrequenciesInLinearTime) {
    CountingQuotientFilter<std::uint64_t, 12> cqf1(8); // 256 slots
    CountingQuotientFilter<std::uint64_t, 12> cqf2(8);

    for (std::uint64_t i = 0; i < 60; ++i) {
        ASSERT_TRUE(cqf1.insert(i, i + 1ULL));
    }
    for (std::uint64_t i = 40; i < 100; ++i) {
        ASSERT_TRUE(cqf2.insert(i, (i + 1ULL) * 10ULL));
    }
    const std::uint64_t expected_total = cqf1.total_count() + cqf2.total_count();

    cqf1.merge(cqf2);
    EXPECT_EQ(cqf1.total_count(), expected_total);
    for (std::uint64_t i = 0; i < 100; ++i) {
        std::uint64_t expected = 0ULL;
        if (i < 60) {
            expected += i + 1ULL;
        }
        if (i >= 40) {
            expected += (i + 1ULL) * 10ULL;
        }
        EXPECT_GE(cqf1.count(i), expected);
    }

    // Self-merge doubles every frequency
    CountingQuotientFilter<std::uint64_t, 12> self_cqf(8);
    ASSERT_TRUE(self_cqf.insert(777ULL, 500ULL));
    ASSERT_TRUE(self_cqf.insert(888ULL, 1ULL));
    self_cqf.merge(self_cqf);
    EXPECT_EQ(self_cqf.count(777ULL), 1000ULL);
    EXPECT_EQ(self_cqf.count(888ULL), 2ULL);

    // Empty merge (both directions)
    CountingQuotientFilter<std::uint64_t, 12> empty_cqf(8);
    self_cqf.merge(empty_cqf);
    EXPECT_EQ(self_cqf.count(777ULL), 1000ULL);
    empty_cqf.merge(self_cqf);
    EXPECT_EQ(empty_cqf.count(777ULL), 1000ULL);
    EXPECT_EQ(empty_cqf.count(888ULL), 2ULL);

    // Overflow merge expands quotient_bits automatically
    CountingQuotientFilter<std::uint64_t, 8> big1(5); // 32 slots
    CountingQuotientFilter<std::uint64_t, 8> big2(5);
    for (std::uint64_t i = 0; i < 24; ++i) {
        ASSERT_TRUE(big1.insert(i, 1ULL));
        ASSERT_TRUE(big2.insert(i + 5000ULL, 1ULL));
    }
    big1.merge(big2);
    EXPECT_GE(big1.quotient_bits(), 6U);
    for (std::uint64_t i = 0; i < 24; ++i) {
        EXPECT_TRUE(big1.contains(i));
        EXPECT_TRUE(big1.contains(i + 5000ULL));
    }

    // Mismatched dimensions throw
    CountingQuotientFilter<std::uint64_t, 8> mismatch(7);
    EXPECT_THROW(big1.merge(mismatch), std::invalid_argument);
}

TEST(CountingQuotientFilterTest, EmpiricalFPRStrictlyWithinBound) {
    constexpr std::size_t q = 14;    // 16384 slots
    constexpr std::size_t n = 12288; // alpha = 0.75
    CountingQuotientFilter<std::uint64_t, 8> cqf(q);

    for (std::uint64_t i = 0; i < n; ++i) {
        ASSERT_TRUE(cqf.insert(i * 2ULL));
    }
    for (std::uint64_t i = 0; i < n; ++i) {
        ASSERT_TRUE(cqf.contains(i * 2ULL));
    }

    constexpr std::size_t kQueries = 200000;
    std::size_t fps = 0;
    for (std::uint64_t i = 0; i < kQueries; ++i) {
        if (cqf.contains(i * 2ULL + 1ULL)) {
            ++fps;
        }
    }
    const double empirical_fpr = static_cast<double>(fps) / static_cast<double>(kQueries);
    EXPECT_LE(empirical_fpr, 1.0 / 256.0);
}

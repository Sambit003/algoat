#include "algoat/sketches/count_min.hpp"
#include "algoat/sketches/heavy_keeper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// Slice 1: Construction, Parameter Validation, Sizing, Clear, K == 0
// ============================================================================

TEST(HeavyKeeperTest, DefaultConstructionAndAccessors) {
    HeavyKeeper<> hk;
    EXPECT_DOUBLE_EQ(HeavyKeeper<>::decay_base, 1.08);
    EXPECT_DOUBLE_EQ(hk.decay_parameter(), 1.08);
    EXPECT_EQ(hk.capacity_k(), 100U);
    EXPECT_EQ(hk.depth(), 4U);
    EXPECT_EQ(hk.width(), 2048U);
    EXPECT_TRUE(hk.top_k().empty());
    EXPECT_EQ(hk.estimate(42ULL), 0ULL);
}

TEST(HeavyKeeperTest, RejectsInvalidDecayParameter) {
    EXPECT_THROW((HeavyKeeper<>(1.0)), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(0.99)), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(0.0)), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(-1.08)), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(std::numeric_limits<double>::quiet_NaN())), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(std::numeric_limits<double>::infinity())), std::invalid_argument);
    EXPECT_THROW((HeavyKeeper<>(-std::numeric_limits<double>::infinity())), std::invalid_argument);
}

TEST(HeavyKeeperTest, ConstantMemoryFootprintBound) {
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    const std::size_t table_bytes = std::size_t{4} * 2048U * 4U;
    const std::size_t initial_bytes = hk.size_in_bytes();
    EXPECT_GE(initial_bytes, table_bytes);
    // Strictly bounded by D * W * 4 + O(K) heap/index entries
    EXPECT_LE(initial_bytes, table_bytes + 16384U);
}

TEST(HeavyKeeperTest, ClearResetsEmptyState) {
    HeavyKeeper<uint64_t, 16, 4, 64> hk(1.08, 12345ULL);
    hk.clear();
    EXPECT_TRUE(hk.top_k().empty());
    EXPECT_EQ(hk.estimate(1ULL), 0ULL);
}

TEST(HeavyKeeperTest, ZeroCapacityKIsValidSketchOnlyMode) {
    HeavyKeeper<uint64_t, 0, 4, 64> hk;
    EXPECT_EQ(hk.capacity_k(), 0U);
    EXPECT_TRUE(hk.top_k().empty());
    EXPECT_EQ(hk.size_in_bytes(), std::size_t{4} * 64U * 4U);
}

// ============================================================================
// Slice 2: Single-Item Update, Estimate, Exact Small-Domain Top-K, Eviction
// ============================================================================

TEST(HeavyKeeperTest, ZeroCountUpdateIsNoOp) {
    HeavyKeeper<uint64_t, 16, 4, 128> hk;
    hk.update(42ULL, 0);
    EXPECT_EQ(hk.estimate(42ULL), 0ULL);
    EXPECT_TRUE(hk.top_k().empty());
}

TEST(HeavyKeeperTest, ExactTrackingWhenDistinctKeysAtMostK) {
    HeavyKeeper<uint64_t, 10, 4, 256> hk;
    for (uint64_t key = 1; key <= 8; ++key) {
        for (uint64_t c = 0; c < key * 10; ++c) {
            hk.update(key, 1);
        }
    }

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 8U);
    for (std::size_t i = 0; i < 8; ++i) {
        const uint64_t expected_key = 8 - i;
        EXPECT_EQ(top[i].key, expected_key);
        EXPECT_EQ(top[i].estimated_frequency, expected_key * 10);
        EXPECT_EQ(hk.estimate(expected_key), expected_key * 10);
    }
    EXPECT_EQ(hk.estimate(999ULL), 0ULL);
}

TEST(HeavyKeeperTest, TopKEvictsMinimumAndMaintainsDescendingOrder) {
    HeavyKeeper<uint64_t, 3, 4, 256> hk;
    for (int i = 0; i < 5; ++i) {
        hk.update(1ULL);
    }
    for (int i = 0; i < 20; ++i) {
        hk.update(2ULL);
    }
    for (int i = 0; i < 15; ++i) {
        hk.update(3ULL);
    }
    // Key 4 surpasses minimum (5) and must evict key 1
    for (int i = 0; i < 30; ++i) {
        hk.update(4ULL);
    }

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 3U);
    EXPECT_EQ(top[0].key, 4ULL);
    EXPECT_EQ(top[0].estimated_frequency, 30ULL);
    EXPECT_EQ(top[1].key, 2ULL);
    EXPECT_EQ(top[1].estimated_frequency, 20ULL);
    EXPECT_EQ(top[2].key, 3ULL);
    EXPECT_EQ(top[2].estimated_frequency, 15ULL);
}

TEST(HeavyKeeperTest, SupportsStringKeysAndNonPowerOfTwoWidth) {
    HeavyKeeper<std::string, 4, 4, 100> hk;
    for (int i = 0; i < 40; ++i) {
        hk.update("alpha");
    }
    for (int i = 0; i < 25; ++i) {
        hk.update("beta");
    }
    for (int i = 0; i < 10; ++i) {
        hk.update("gamma");
    }

    EXPECT_EQ(hk.estimate("alpha"), 40ULL);
    EXPECT_EQ(hk.estimate("beta"), 25ULL);
    EXPECT_EQ(hk.estimate("gamma"), 10ULL);
    EXPECT_EQ(hk.estimate("unseen"), 0ULL);

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 3U);
    EXPECT_EQ(top[0].key, "alpha");
    EXPECT_EQ(top[1].key, "beta");
    EXPECT_EQ(top[2].key, "gamma");
}

TEST(HeavyKeeperTest, ClearAfterUpdatesRestoresFreshBehavior) {
    HeavyKeeper<uint64_t, 8, 4, 128> hk(1.08, 777ULL);
    for (int i = 0; i < 50; ++i) {
        hk.update(10ULL);
    }
    ASSERT_EQ(hk.estimate(10ULL), 50ULL);
    ASSERT_EQ(hk.top_k().size(), 1U);

    hk.clear();
    EXPECT_EQ(hk.estimate(10ULL), 0ULL);
    EXPECT_TRUE(hk.top_k().empty());

    hk.update(20ULL);
    EXPECT_EQ(hk.estimate(20ULL), 1ULL);
    ASSERT_EQ(hk.top_k().size(), 1U);
    EXPECT_EQ(hk.top_k()[0].key, 20ULL);
}

TEST(HeavyKeeperTest, ZeroCapacityKTracksEstimatesWithoutHeap) {
    HeavyKeeper<uint64_t, 0, 4, 256> hk;
    for (int i = 0; i < 35; ++i) {
        hk.update(123ULL);
    }
    EXPECT_EQ(hk.estimate(123ULL), 35ULL);
    EXPECT_TRUE(hk.top_k().empty());
}

// ============================================================================
// Slice 3: Exponential Decay, 16-Bit Saturation Immunity, Custom Decay LUT
// ============================================================================

TEST(HeavyKeeperTest, ElephantImmuneToMouseCollisionStorm) {
    // 1. Single-bucket sketch-only mode forces 100% hash collision for all 50,000 mice:
    //    elephant counter (>= 700 > zero_cutoff) must suffer zero decays.
    HeavyKeeper<uint64_t, 0, 1, 1> sketch_only(1.08, 42ULL);
    constexpr uint64_t kElephant = 777ULL;
    for (int i = 0; i < 700; ++i) {
        sketch_only.update(kElephant, 1);
    }
    for (uint64_t mouse = 1000; mouse < 51000; ++mouse) {
        sketch_only.update(mouse, 1);
    }
    EXPECT_GE(sketch_only.estimate(kElephant), 700ULL);

    // 2. With heap tracking (K = 2, Depth = 1, Width = 1), even 16-bit fingerprint
    //    collisions among 50,000 mice cannot corrupt or evict the elephant.
    HeavyKeeper<uint64_t, 2, 1, 1> hk_one_bucket(1.08, 42ULL);
    for (int i = 0; i < 700; ++i) {
        hk_one_bucket.update(kElephant, 1);
    }
    for (uint64_t mouse = 1000; mouse < 51000; ++mouse) {
        hk_one_bucket.update(mouse, 1);
    }

    auto top_one = hk_one_bucket.top_k();
    ASSERT_FALSE(top_one.empty());
    EXPECT_EQ(top_one[0].key, kElephant);
    EXPECT_EQ(top_one[0].estimated_frequency, 700ULL);

    // 3. Full heap (K = 2, Depth = 2, Width = 16): elephant (700) above heap_min (20)
    //    remains completely uncorrupted across 50,000 colliding mice.
    HeavyKeeper<uint64_t, 2, 2, 16> hk_full(1.08, 42ULL);
    for (int i = 0; i < 700; ++i) {
        hk_full.update(kElephant, 1);
    }
    for (int i = 0; i < 20; ++i) {
        hk_full.update(888ULL, 1);
    }
    for (uint64_t mouse = 1000; mouse < 51000; ++mouse) {
        hk_full.update(mouse, 1);
    }

    auto top_full = hk_full.top_k();
    ASSERT_EQ(top_full.size(), 2U);
    EXPECT_EQ(top_full[0].key, kElephant);
    EXPECT_EQ(top_full[0].estimated_frequency, 700ULL);
}

TEST(HeavyKeeperTest, MouseFlowsRapidlyDecayedByEmergingElephant) {
    HeavyKeeper<uint64_t, 1, 1, 1> hk(1.08, 99ULL);
    hk.update(1ULL, 1); // transient mouse
    for (int i = 0; i < 500; ++i) {
        hk.update(2ULL, 1); // emerging elephant
    }

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 1U);
    EXPECT_EQ(top[0].key, 2ULL);
    EXPECT_GE(top[0].estimated_frequency, 490ULL);
}

TEST(HeavyKeeperTest, CountsExceedingUint16MaxPreserveExactRankingAndEstimates) {
    HeavyKeeper<uint64_t, 5, 4, 128> hk(1.08, 2026ULL);
    const std::vector<std::pair<uint64_t, uint64_t>> elephants = {
        {10ULL, 70000ULL},  {20ULL, 120000ULL}, {30ULL, 90000ULL},
        {40ULL, 200000ULL}, {50ULL, 150000ULL},
    };
    for (const auto& [key, freq] : elephants) {
        for (uint64_t i = 0; i < freq; ++i) {
            hk.update(key, 1);
        }
    }

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 5U);
    EXPECT_EQ(top[0].key, 40ULL);
    EXPECT_EQ(top[0].estimated_frequency, 200000ULL);
    EXPECT_EQ(top[1].key, 50ULL);
    EXPECT_EQ(top[1].estimated_frequency, 150000ULL);
    EXPECT_EQ(top[2].key, 20ULL);
    EXPECT_EQ(top[2].estimated_frequency, 120000ULL);
    EXPECT_EQ(top[3].key, 30ULL);
    EXPECT_EQ(top[3].estimated_frequency, 90000ULL);
    EXPECT_EQ(top[4].key, 10ULL);
    EXPECT_EQ(top[4].estimated_frequency, 70000ULL);

    EXPECT_EQ(hk.estimate(40ULL), 200000ULL);
    EXPECT_EQ(hk.estimate(10ULL), 70000ULL);
}

TEST(HeavyKeeperTest, CustomSmallDecayBaseUsesTwoLevelLut) {
    // b = 1.005 has zero_cutoff ~ 4450 > 1024, exercising the high-radix LUT path in table_
    HeavyKeeper<uint64_t, 0, 1, 1> hk_sketch(1.005, 1337ULL);
    const std::size_t bytes_before = hk_sketch.size_in_bytes();

    for (int i = 0; i < 2000; ++i) {
        hk_sketch.update(1ULL, 1);
    }
    // Collide when bucket count is 2000 (> 1024, < zero_cutoff), querying lut_hi_
    for (uint64_t mouse = 100; mouse < 2100; ++mouse) {
        hk_sketch.update(mouse, 1);
    }

    EXPECT_EQ(hk_sketch.size_in_bytes(), bytes_before);
    EXPECT_GE(hk_sketch.estimate(1ULL), 1990ULL);

    // Also verify with heap tracking
    HeavyKeeper<uint64_t, 4, 1, 1> hk(1.005, 1337ULL);
    for (int i = 0; i < 2000; ++i) {
        hk.update(1ULL, 1);
    }
    for (uint64_t mouse = 100; mouse < 2100; ++mouse) {
        hk.update(mouse, 1);
    }
    auto top = hk.top_k();
    ASSERT_FALSE(top.empty());
    EXPECT_EQ(top[0].key, 1ULL);
    EXPECT_EQ(top[0].estimated_frequency, 2000ULL);
}

TEST(HeavyKeeperTest, Uint64MaxSaturatingAccumulationDoesNotWrap) {
    HeavyKeeper<uint64_t, 4, 4, 64> hk;
    const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 5ULL;
    hk.update(1ULL, near_max);
    hk.update(1ULL, 100ULL);
    EXPECT_EQ(hk.estimate(1ULL), std::numeric_limits<uint64_t>::max());
}

// ============================================================================
// Slice 4: Batch update(key, count > 1) and Exact Geometric Skipping
// ============================================================================

TEST(HeavyKeeperTest, ExactTrackingEvenInSingleBucketWhenDistinctKeysAtMostK) {
    // Disjoint heap/table ensures <= K distinct keys are tracked with 100% accuracy
    // even when Depth=1, Width=1 forces 100% bucket collisions and potential fp collisions.
    HeavyKeeper<uint64_t, 8, 1, 1> hk(1.08, 42ULL);
    for (uint64_t key = 1; key <= 8; ++key) {
        hk.update(key, key * 7ULL);
    }
    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 8U);
    for (std::size_t i = 0; i < 8; ++i) {
        const uint64_t expected_key = 8 - i;
        EXPECT_EQ(top[i].key, expected_key);
        EXPECT_EQ(top[i].estimated_frequency, expected_key * 7ULL);
        EXPECT_EQ(hk.estimate(expected_key), expected_key * 7ULL);
    }
}

namespace {

struct ThrowingKey {
    uint64_t id{0};
    inline static bool should_throw_on_copy = false;

    ThrowingKey() = default;
    explicit ThrowingKey(uint64_t v) noexcept : id(v) {}
    ThrowingKey(const ThrowingKey& other) : id(other.id) {
        if (should_throw_on_copy) {
            throw std::runtime_error("simulated key copy failure");
        }
    }
    ThrowingKey(ThrowingKey&&) noexcept = default;
    ThrowingKey& operator=(const ThrowingKey& other) {
        if (should_throw_on_copy) {
            throw std::runtime_error("simulated key copy failure");
        }
        id = other.id;
        return *this;
    }
    ThrowingKey& operator=(ThrowingKey&&) noexcept = default;
    bool operator==(const ThrowingKey& other) const noexcept = default;
    bool operator<(const ThrowingKey& other) const noexcept {
        return id < other.id;
    }
};

} // namespace

template <> struct std::hash<ThrowingKey> {
    std::size_t operator()(const ThrowingKey& k) const noexcept {
        return static_cast<std::size_t>(k.id);
    }
};

TEST(HeavyKeeperTest, EvictionMaintainsHeapIndexInvariantsWhenKeyCopyThrows) {
    ThrowingKey::should_throw_on_copy = false;
    HeavyKeeper<ThrowingKey, 2, 4, 64> hk(1.08, 42ULL);
    hk.update(ThrowingKey{1}, 10ULL);
    hk.update(ThrowingKey{2}, 20ULL);

    ThrowingKey::should_throw_on_copy = true;
    EXPECT_THROW(hk.update(ThrowingKey{3}, 50ULL), std::runtime_error);
    ThrowingKey::should_throw_on_copy = false;

    // Heap and index map must still be consistent after the failed eviction
    EXPECT_EQ(hk.estimate(ThrowingKey{1}), 10ULL);
    EXPECT_EQ(hk.estimate(ThrowingKey{2}), 20ULL);
    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 2U);
    EXPECT_EQ(top[0].key.id, 2ULL);
    EXPECT_EQ(top[1].key.id, 1ULL);

    // Subsequent updates to existing keys must continue to work cleanly
    hk.update(ThrowingKey{1}, 5ULL);
    EXPECT_EQ(hk.estimate(ThrowingKey{1}), 15ULL);
}

TEST(HeavyKeeperTest, BatchUpdateDecaysAndEvictsLowCountIncumbent) {
    // Verify Geometric batch decay directly in sketch-only mode (K=0, 1 bucket)
    HeavyKeeper<uint64_t, 0, 1, 1> hk_sketch(1.08, 1234ULL);
    hk_sketch.update(1ULL, 5ULL);
    ASSERT_EQ(hk_sketch.estimate(1ULL), 5ULL);
    hk_sketch.update(2ULL, 1000ULL);
    EXPECT_GE(hk_sketch.estimate(2ULL), 900ULL);
    EXPECT_LE(hk_sketch.estimate(2ULL), 1000ULL);

    // And with K=1 heap eviction
    HeavyKeeper<uint64_t, 1, 1, 1> hk(1.08, 1234ULL);
    hk.update(1ULL, 5ULL);
    ASSERT_EQ(hk.estimate(1ULL), 5ULL);
    hk.update(2ULL, 1000ULL);
    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 1U);
    EXPECT_EQ(top[0].key, 2ULL);
    EXPECT_EQ(top[0].estimated_frequency, 1000ULL);
}

TEST(HeavyKeeperTest, BatchUpdateHugeCountUsesGeometricSkipWithoutLatencyCliff) {
    // Directly exercise Geometric skipping against count=100 in a 1-bucket sketch
    HeavyKeeper<uint64_t, 0, 1, 1> hk_sketch(1.08, 5678ULL);
    hk_sketch.update(1ULL, 100ULL);
    hk_sketch.update(2ULL, 1000000000ULL);
    EXPECT_EQ(hk_sketch.estimate(2ULL), std::numeric_limits<uint16_t>::max());

    HeavyKeeper<uint64_t, 1, 1, 1> hk(1.08, 5678ULL);
    hk.update(1ULL, 100ULL);
    hk.update(2ULL, 1000000000ULL);
    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 1U);
    EXPECT_EQ(top[0].key, 2ULL);
    EXPECT_GT(top[0].estimated_frequency, 900000000ULL);
}

TEST(HeavyKeeperTest, BatchUpdateAdmitsLargeNewFlowOnFullHeap) {
    HeavyKeeper<uint64_t, 4, 4, 256> hk(1.08, 42ULL);
    hk.update(1ULL, 50ULL);
    hk.update(2ULL, 60ULL);
    hk.update(3ULL, 70ULL);
    hk.update(4ULL, 80ULL);

    // New key arrives with batch count 500 > heap_min (50)
    hk.update(999ULL, 500ULL);

    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 4U);
    EXPECT_EQ(top[0].key, 999ULL);
    EXPECT_EQ(top[0].estimated_frequency, 500ULL);
}

// ============================================================================
// Slice 5: Acceptance Criteria — Zipfian 10^7 Precision/Recall & CMS FPR
// ============================================================================

namespace {

// O(1) exact discrete Zipf sampler using Walker-Vose Alias Method
class ZipfAliasSampler {
public:
    ZipfAliasSampler(std::size_t n, double alpha) : n_(n), prob_(n), alias_(n) {
        std::vector<double> weights(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            weights[i] = std::pow(static_cast<double>(i + 1), -alpha);
            sum += weights[i];
        }

        std::vector<std::size_t> small;
        std::vector<std::size_t> large;
        small.reserve(n);
        large.reserve(n);
        const double scale = static_cast<double>(n) / sum;
        for (std::size_t i = 0; i < n; ++i) {
            prob_[i] = weights[i] * scale;
            if (prob_[i] < 1.0) {
                small.push_back(i);
            } else {
                large.push_back(i);
            }
        }

        while (!small.empty() && !large.empty()) {
            const std::size_t l = small.back();
            small.pop_back();
            const std::size_t g = large.back();
            large.pop_back();
            alias_[l] = g;
            prob_[g] = (prob_[g] + prob_[l]) - 1.0;
            if (prob_[g] < 1.0) {
                small.push_back(g);
            } else {
                large.push_back(g);
            }
        }
        while (!large.empty()) {
            prob_[large.back()] = 1.0;
            large.pop_back();
        }
        while (!small.empty()) {
            prob_[small.back()] = 1.0;
            small.pop_back();
        }
    }

    [[nodiscard]] uint64_t sample(uint64_t& rng) const noexcept {
        rng = detail::splitmix64(rng);
        const std::size_t col =
            static_cast<std::size_t>(detail::hk_mulhi_u64(rng, static_cast<uint64_t>(n_)));
        rng = detail::splitmix64(rng);
        constexpr double kInvTwoPow53 = 1.1102230246251565404236316680908e-16;
        const double u = static_cast<double>(rng >> 11) * kInvTwoPow53;
        return static_cast<uint64_t>((u < prob_[col] ? col : alias_[col]) + 1);
    }

private:
    std::size_t n_;
    std::vector<double> prob_;
    std::vector<std::size_t> alias_;
};

} // namespace

TEST(HeavyKeeperTest, ZipfTenMillionPacketsPrecisionRecallAndConstantMemory) {
    constexpr std::size_t kTopK = 100;
    constexpr std::size_t kUniverse = 100000;
    constexpr std::size_t kStreamSize = 10000000;
    const std::array<double, 5> alphas = {1.0, 1.2, 1.5, 2.0, 2.5};

    for (double alpha : alphas) {
        ZipfAliasSampler zipf(kUniverse, alpha);
        HeavyKeeper<uint64_t, kTopK, 4, 2048> hk(1.08, 0xCAFEBABEULL);
        const std::size_t bytes_before = hk.size_in_bytes();

        std::vector<uint64_t> exact_counts(kUniverse + 1, 0);
        uint64_t rng = 0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(alpha * 1000.0);

        for (std::size_t i = 0; i < kStreamSize; ++i) {
            const uint64_t key = zipf.sample(rng);
            hk.update(key, 1);
            ++exact_counts[key];
        }

        // Strict constant memory footprint check
        EXPECT_EQ(hk.size_in_bytes(), bytes_before) << "Memory grew at alpha=" << alpha;

        // Compute exact top-K cutoff (handling ties at rank K fairly)
        std::vector<uint64_t> sorted_freqs(exact_counts.begin() + 1, exact_counts.end());
        std::nth_element(sorted_freqs.begin(), sorted_freqs.begin() + (kTopK - 1),
                         sorted_freqs.end(), std::greater<uint64_t>{});
        const uint64_t kth_freq = sorted_freqs[kTopK - 1];

        const auto reported = hk.top_k();
        ASSERT_EQ(reported.size(), kTopK) << "alpha=" << alpha;

        std::size_t true_positives = 0;
        for (const auto& hh : reported) {
            if (hh.key >= 1 && hh.key <= kUniverse && exact_counts[hh.key] >= kth_freq) {
                ++true_positives;
            }
        }

        const double precision =
            static_cast<double>(true_positives) / static_cast<double>(reported.size());
        const double recall = static_cast<double>(true_positives) / static_cast<double>(kTopK);

        EXPECT_GE(precision, 0.99)
            << "Precision too low at alpha=" << alpha << " (tp=" << true_positives << ")";
        EXPECT_GE(recall, 0.98) << "Recall too low at alpha=" << alpha << " (tp=" << true_positives
                                << ")";
    }
}

TEST(HeavyKeeperTest, TenXLowerFalsePositiveRateThanCountMinSketch) {
    // Compare HeavyKeeper vs CountMinSketch (+ Top-K min-heap) at matched ~8 KB tight memory
    // on a skewed stream with heavy mouse-flow traffic (mirroring USENIX ATC '18 tight-SRAM
    // regime).
    constexpr std::size_t kTopK = 100;
    constexpr std::size_t kUniverse = 200000;
    constexpr std::size_t kStreamSize = 1000000;

    ZipfAliasSampler zipf(kUniverse, 1.0);
    // HeavyKeeper table: 4 * 512 * 4 = 8,192 bytes
    HeavyKeeper<uint64_t, kTopK, 4, 512> hk(1.08, 0xDEADBEEFULL);
    // Standard Count-Min Sketch: epsilon=0.0053 -> w=513, delta=0.02 -> d=4 -> 8,208 bytes
    CountMinSketch<uint64_t, uint32_t> cms(0.0053, 0.02, false);

    // Companion Top-K tracker for Count-Min Sketch (CM+Heap paradigm)
    std::unordered_map<uint64_t, uint32_t> cms_heap;
    cms_heap.reserve(kTopK * 2);
    uint64_t cms_min_key = 0;
    uint32_t cms_min_val = 0;
    auto recompute_cms_min = [&]() {
        cms_min_val = std::numeric_limits<uint32_t>::max();
        for (const auto& [k, v] : cms_heap) {
            if (v < cms_min_val) {
                cms_min_val = v;
                cms_min_key = k;
            }
        }
    };

    std::vector<uint64_t> exact_counts(kUniverse + 1, 0);
    uint64_t rng = 0xBEEFCAFE12345678ULL;
    for (std::size_t i = 0; i < kStreamSize; ++i) {
        const uint64_t key = zipf.sample(rng);
        hk.update(key, 1);
        cms.add(key, 1);
        ++exact_counts[key];

        const uint32_t est = cms.estimate(key);
        auto it = cms_heap.find(key);
        if (it != cms_heap.end()) {
            it->second = est;
            if (key == cms_min_key) {
                recompute_cms_min();
            }
        } else if (cms_heap.size() < kTopK) {
            cms_heap.emplace(key, est);
            if (cms_heap.size() == kTopK) {
                recompute_cms_min();
            }
        } else if (est > cms_min_val) {
            cms_heap.erase(cms_min_key);
            cms_heap.emplace(key, est);
            recompute_cms_min();
        }
    }

    std::vector<uint64_t> sorted_freqs(exact_counts.begin() + 1, exact_counts.end());
    std::nth_element(sorted_freqs.begin(), sorted_freqs.begin() + (kTopK - 1), sorted_freqs.end(),
                     std::greater<uint64_t>{});
    const uint64_t kth_freq = sorted_freqs[kTopK - 1];

    std::size_t hk_fp = 0;
    for (const auto& hh : hk.top_k()) {
        if (exact_counts[hh.key] < kth_freq) {
            ++hk_fp;
        }
    }

    std::size_t cms_fp = 0;
    for (const auto& [k, _] : cms_heap) {
        if (exact_counts[k] < kth_freq) {
            ++cms_fp;
        }
    }

    // HeavyKeeper must achieve > 10x lower false positive rate than Count-Min Sketch
    EXPECT_GT(cms_fp, 10U * std::max<std::size_t>(1U, hk_fp))
        << "hk_fp=" << hk_fp << ", cms_fp=" << cms_fp;
}

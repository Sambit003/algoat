#include "algoat/sketches/count_min.hpp"
#include "algoat/sketches/count_sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// Slice 1: Construction, Static Accessors, Empty Queries, Clear
// ============================================================================

TEST(CountSketchTest, DefaultConstructionAndStaticAccessors) {
    CountSketch<> cs;
    static_assert(std::is_same_v<CountSketch<>::key_type, uint64_t>);
    static_assert(CountSketch<>::depth() == 5U);
    static_assert(CountSketch<>::width() == 2048U);
    static_assert(CountSketch<>::memory_bytes() == std::size_t{5} * 2048U * sizeof(int32_t));

    EXPECT_EQ(cs.depth(), 5U);
    EXPECT_EQ(cs.width(), 2048U);
    EXPECT_EQ(cs.memory_bytes(), 40960U);
    EXPECT_EQ(cs.seed(), CountSketch<>::kDefaultSeed);
    EXPECT_EQ(cs.estimate(42ULL), 0LL);
    EXPECT_DOUBLE_EQ(cs.estimate_f2(), 0.0);

    CountSketch<> other;
    EXPECT_DOUBLE_EQ(cs.inner_product(other), 0.0);
}

TEST(CountSketchTest, SeededConstructionStoresSeedAndStartsZeroed) {
    constexpr uint64_t kSeed = 0xCAFEBABE12345678ULL;
    CountSketch<uint64_t, 3, 64> cs(kSeed);
    EXPECT_EQ(cs.seed(), kSeed);
    EXPECT_EQ(cs.depth(), 3U);
    EXPECT_EQ(cs.width(), 64U);
    EXPECT_EQ(cs.memory_bytes(), std::size_t{3} * 64U * sizeof(int32_t));
    EXPECT_EQ(cs.estimate(0ULL), 0LL);
    EXPECT_DOUBLE_EQ(cs.estimate_f2(), 0.0);
}

TEST(CountSketchTest, ClearOnEmptySketchKeepsStateZeroed) {
    CountSketch<uint64_t, 5, 128> cs(12345ULL);
    cs.clear();
    EXPECT_EQ(cs.seed(), 12345ULL);
    EXPECT_EQ(cs.estimate(99ULL), 0LL);
    EXPECT_DOUBLE_EQ(cs.estimate_f2(), 0.0);
}

// ============================================================================
// Slice 2: Update, Estimate, Turnstile Deletions, Saturation, Depths & Keys
// ============================================================================

TEST(CountSketchTest, SingleKeyPositiveNegativeAndCancellation) {
    CountSketch<uint64_t, 5, 2048> cs;
    cs.update(42ULL, 0);
    EXPECT_EQ(cs.estimate(42ULL), 0LL);

    cs.update(42ULL);
    EXPECT_EQ(cs.estimate(42ULL), 1LL);

    cs.update(42ULL, 99);
    EXPECT_EQ(cs.estimate(42ULL), 100LL);

    // Turnstile deletion
    cs.update(42ULL, -40);
    EXPECT_EQ(cs.estimate(42ULL), 60LL);

    // Net negative frequency
    cs.update(42ULL, -100);
    EXPECT_EQ(cs.estimate(42ULL), -40LL);

    // Exact cancellation back to zero
    cs.update(42ULL, 40);
    EXPECT_EQ(cs.estimate(42ULL), 0LL);
}

TEST(CountSketchTest, ExtremeInt64WeightsSaturateWithoutOverflowUB) {
    // Width = 1 forces single counter per row so every estimate reflects exact saturation
    CountSketch<uint64_t, 5, 1> cs(0x11223344ULL);

    cs.update(7ULL, std::numeric_limits<int64_t>::max());
    const int64_t sat_pos = cs.estimate(7ULL);
    // Depending on sign bit of each row:
    // if sign == +1 -> counter = INT32_MAX -> est = +INT32_MAX
    // if sign == -1 -> counter = INT32_MIN -> est = -INT32_MIN = +2147483648
    EXPECT_GE(sat_pos, static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    EXPECT_LE(sat_pos, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL);

    cs.clear();
    cs.update(7ULL, std::numeric_limits<int64_t>::min());
    const int64_t sat_neg = cs.estimate(7ULL);
    EXPECT_LE(sat_neg, static_cast<int64_t>(std::numeric_limits<int32_t>::min()) + 1LL);
    EXPECT_GE(sat_neg, static_cast<int64_t>(std::numeric_limits<int32_t>::min()));

    // Opposite-sign recovery across full 32-bit span:
    // Start at -INT32_MAX (-2147483647), add +3'000'000'000 -> +852'516'353
    cs.clear();
    cs.update(7ULL, -static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    cs.update(7ULL, 3000000000LL);
    EXPECT_EQ(cs.estimate(7ULL), 852516353LL);
}

TEST(CountSketchTest, OddEvenAndLargeDepthsWithNonPowerOfTwoWidth) {
    // Depth = 1, non-power-of-two Width = 100
    CountSketch<uint64_t, 1, 100> cs1;
    cs1.update(10ULL, 15);
    EXPECT_EQ(cs1.estimate(10ULL), 15LL);

    // Depth = 2 (even midpoint median), non-power-of-two Width = 97
    CountSketch<uint64_t, 2, 97> cs2;
    cs2.update(10ULL, 25);
    EXPECT_EQ(cs2.estimate(10ULL), 25LL);

    // Depth = 4 (even sorting-network median), Width = 100
    CountSketch<uint64_t, 4, 100> cs4;
    cs4.update(10ULL, -33);
    EXPECT_EQ(cs4.estimate(10ULL), -33LL);

    // Depth = 17 (> 16 nth_element median fallback), Width = 63
    CountSketch<uint64_t, 17, 63> cs17;
    cs17.update(10ULL, 77);
    EXPECT_EQ(cs17.estimate(10ULL), 77LL);

    // Depth = 18 (even > 16 nth_element fallback), Width = 63
    CountSketch<uint64_t, 18, 63> cs18;
    cs18.update(10ULL, -88);
    EXPECT_EQ(cs18.estimate(10ULL), -88LL);
}

TEST(CountSketchTest, SupportsStringKeysAndClearAfterUpdates) {
    CountSketch<std::string, 5, 512> cs;
    cs.update("alpha", 120);
    cs.update("beta", -45);
    EXPECT_EQ(cs.estimate("alpha"), 120LL);
    EXPECT_EQ(cs.estimate("beta"), -45LL);

    cs.clear();
    EXPECT_EQ(cs.estimate("alpha"), 0LL);
    EXPECT_EQ(cs.estimate("beta"), 0LL);
}

// ============================================================================
// Slice 3: Merge Linearity, Self-Merge, and SIMD Signed 32-Bit Saturation
// ============================================================================

TEST(CountSketchTest, MergeIsLinearAndCommutative) {
    CountSketch<uint64_t, 5, 2048> a;
    CountSketch<uint64_t, 5, 2048> b;
    CountSketch<uint64_t, 5, 2048> combined;

    for (uint64_t k = 1; k <= 50; ++k) {
        const int64_t wa = static_cast<int64_t>(k * 3) - 60;
        const int64_t wb = static_cast<int64_t>(k * 5) - 100;
        a.update(k, wa);
        b.update(k, wb);
        combined.update(k, wa);
        combined.update(k, wb);
    }

    CountSketch<uint64_t, 5, 2048> ab = a;
    ab.merge(b);

    CountSketch<uint64_t, 5, 2048> ba = b;
    ba.merge(a);

    for (uint64_t k = 1; k <= 50; ++k) {
        EXPECT_EQ(ab.estimate(k), combined.estimate(k));
        EXPECT_EQ(ba.estimate(k), combined.estimate(k));
    }
}

TEST(CountSketchTest, SelfMergeDoublesEstimatesAndSaturates) {
    CountSketch<uint64_t, 5, 64> cs;
    cs.update(11ULL, 500);
    cs.update(22ULL, -300);
    cs.merge(cs);
    EXPECT_EQ(cs.estimate(11ULL), 1000LL);
    EXPECT_EQ(cs.estimate(22ULL), -600LL);

    // Self-merge at saturation boundary
    CountSketch<uint64_t, 5, 1> sat_cs(0x99887766ULL);
    sat_cs.update(1ULL, 1500000000LL);
    sat_cs.merge(sat_cs);
    const int64_t est = sat_cs.estimate(1ULL);
    EXPECT_GE(est, static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    EXPECT_LE(est, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL);
}

TEST(CountSketchTest, MergeSigned32BitSaturationBoundariesAcrossSimdAndTailLanes) {
    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMinI32 = std::numeric_limits<int32_t>::min();

    // Test both SIMD-multiple width (64) and odd tail width (23)
    auto verify_boundaries = [&](auto& a, auto& b) {
        // Case 1: Positive overflow (INT32_MAX + 1) and (INT32_MAX + INT32_MAX)
        a.clear();
        b.clear();
        a.update(1ULL, kMaxI32);
        b.update(1ULL, 1);
        a.merge(b);
        EXPECT_GE(a.estimate(1ULL), kMaxI32);
        EXPECT_LE(a.estimate(1ULL), kMaxI32 + 1LL);

        a.clear();
        b.clear();
        a.update(1ULL, kMaxI32);
        b.update(1ULL, kMaxI32);
        a.merge(b);
        EXPECT_GE(a.estimate(1ULL), kMaxI32);
        EXPECT_LE(a.estimate(1ULL), kMaxI32 + 1LL);

        // Case 2: Negative overflow (INT32_MIN - 1) and (INT32_MIN + INT32_MIN)
        a.clear();
        b.clear();
        a.update(2ULL, kMinI32);
        b.update(2ULL, -1);
        a.merge(b);
        EXPECT_LE(a.estimate(2ULL), kMinI32 + 1LL);
        EXPECT_GE(a.estimate(2ULL), kMinI32);

        a.clear();
        b.clear();
        a.update(2ULL, kMinI32);
        b.update(2ULL, kMinI32);
        a.merge(b);
        EXPECT_LE(a.estimate(2ULL), kMinI32 + 1LL);
        EXPECT_GE(a.estimate(2ULL), kMinI32);

        // Case 3: Opposite-sign extreme cancellation (INT32_MAX + (-INT32_MAX) == 0)
        a.clear();
        b.clear();
        a.update(3ULL, kMaxI32);
        b.update(3ULL, -kMaxI32);
        a.merge(b);
        EXPECT_EQ(a.estimate(3ULL), 0LL);

        // Case 4: Exact INT32_MAX + INT32_MIN == -1 (for rows with sign +1) or +1 (sign -1)
        // Update with +kMaxI32 and -kMaxI32 - 1 (saturates sign=+1 rows to kMinI32, sign=-1 rows
        // to kMaxI32; when merged with +kMaxI32, sign=+1 gives -1, sign=-1 gives 0)
        a.clear();
        b.clear();
        a.update(4ULL, kMaxI32);
        b.update(4ULL, -kMaxI32 - 1LL);
        a.merge(b);
        EXPECT_GE(a.estimate(4ULL), -1LL);
        EXPECT_LE(a.estimate(4ULL), 0LL);
    };

    CountSketch<uint64_t, 5, 64> a64(0x1234ULL), b64(0x1234ULL);
    verify_boundaries(a64, b64);

    CountSketch<uint64_t, 5, 23> a23(0x5678ULL), b23(0x5678ULL);
    verify_boundaries(a23, b23);

    CountSketch<uint64_t, 5, 1> a1(0x9ABCULL), b1(0x9ABCULL);
    verify_boundaries(a1, b1);
}

namespace {

struct ZipfSampler {
    std::vector<double> cdf;

    explicit ZipfSampler(std::size_t num_keys, double alpha) : cdf(num_keys) {
        double sum = 0.0;
        for (std::size_t i = 1; i <= num_keys; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i), alpha);
            cdf[i - 1] = sum;
        }
        for (double& v : cdf) {
            v /= sum;
        }
    }

    [[nodiscard]] uint64_t sample(uint64_t& rng) const noexcept {
        rng = detail::splitmix64(rng);
        const double u =
            static_cast<double>(rng & 0xFFFFFFFFULL) / static_cast<double>(0x100000000ULL);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        return static_cast<uint64_t>(std::distance(cdf.begin(), it) + 1);
    }
};

} // namespace

// ============================================================================
// Slice 4: F2 Second Moment & Inner Product Estimation
// ============================================================================

TEST(CountSketchTest, SingleKeyExactF2AndInnerProduct) {
    CountSketch<uint64_t, 5, 2048> a;
    CountSketch<uint64_t, 5, 2048> b;

    a.update(42ULL, -7);
    b.update(42ULL, 11);

    EXPECT_DOUBLE_EQ(a.estimate_f2(), 49.0);
    EXPECT_DOUBLE_EQ(b.estimate_f2(), 121.0);
    EXPECT_DOUBLE_EQ(a.inner_product(a), 49.0);
    EXPECT_DOUBLE_EQ(a.inner_product(b), -77.0);
    EXPECT_DOUBLE_EQ(b.inner_product(a), -77.0);
}

TEST(CountSketchTest, F2AndInnerProductDoNotOverflowOnSaturatedCounters) {
    CountSketch<uint64_t, 5, 32> a;
    CountSketch<uint64_t, 5, 32> b;

    // Populate multiple distinct keys with extreme weights so several buckets saturate near 2^31
    for (uint64_t k = 1; k <= 8; ++k) {
        a.update(k, std::numeric_limits<int32_t>::max());
        b.update(k, std::numeric_limits<int32_t>::max());
    }

    const double f2 = a.estimate_f2();
    const double ip = a.inner_product(b);
    EXPECT_TRUE(std::isfinite(f2));
    EXPECT_TRUE(std::isfinite(ip));
    EXPECT_GT(f2, 1e18);
    EXPECT_DOUBLE_EQ(f2, ip);
}

TEST(CountSketchTest, F2SecondMomentWithinFivePercentOnZipfianDistributions) {
    const double alphas[] = {1.0, 1.2, 1.5};
    constexpr std::size_t kUniverse = 10000;
    constexpr std::size_t kStreamLen = 200000;

    for (double alpha : alphas) {
        ZipfSampler zipf(kUniverse, alpha);
        CountSketch<uint64_t, 5, 2048> cs(0xA5A5A5A5ULL + static_cast<uint64_t>(alpha * 100.0));
        std::unordered_map<uint64_t, int64_t> exact;
        exact.reserve(kUniverse);

        uint64_t rng = 0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(alpha * 1000.0);
        for (std::size_t i = 0; i < kStreamLen; ++i) {
            const uint64_t key = zipf.sample(rng);
            cs.update(key, 1);
            exact[key] += 1;
        }

        double true_f2 = 0.0;
        for (const auto& [key, freq] : exact) {
            const double d = static_cast<double>(freq);
            true_f2 += d * d;
        }

        const double est_f2 = cs.estimate_f2();
        const double rel_error = std::abs(est_f2 - true_f2) / true_f2;
        EXPECT_LT(rel_error, 0.05) << "Zipf alpha=" << alpha << " true_f2=" << true_f2
                                   << " est_f2=" << est_f2 << " rel_error=" << rel_error;
    }
}

TEST(CountSketchTest, InnerProductTracksCorrelatedAndOrthogonalStreams) {
    constexpr std::size_t kUniverse = 5000;
    constexpr std::size_t kStreamLen = 100000;
    ZipfSampler zipf(kUniverse, 1.2);

    CountSketch<uint64_t, 5, 2048> a;
    CountSketch<uint64_t, 5, 2048> b;
    CountSketch<uint64_t, 5, 2048> disjoint;

    std::unordered_map<uint64_t, int64_t> fa;
    std::unordered_map<uint64_t, int64_t> fb;
    std::unordered_map<uint64_t, int64_t> fd;

    uint64_t rng_a = 0xCAFEBABEULL;
    uint64_t rng_b = 0xDEADBEEFULL;
    for (std::size_t i = 0; i < kStreamLen; ++i) {
        const uint64_t ka = zipf.sample(rng_a);
        const uint64_t kb = zipf.sample(rng_b);
        a.update(ka, 1);
        b.update(kb, 1);
        disjoint.update(kb + 1000000ULL, 1);
        fa[ka] += 1;
        fb[kb] += 1;
        fd[kb + 1000000ULL] += 1;
    }

    double true_ip = 0.0;
    double norm_a_sq = 0.0;
    double norm_b_sq = 0.0;
    double norm_d_sq = 0.0;
    for (const auto& [k, va] : fa) {
        norm_a_sq += static_cast<double>(va) * static_cast<double>(va);
        if (auto it = fb.find(k); it != fb.end()) {
            true_ip += static_cast<double>(va) * static_cast<double>(it->second);
        }
    }
    for (const auto& [k, vb] : fb) {
        norm_b_sq += static_cast<double>(vb) * static_cast<double>(vb);
    }
    for (const auto& [k, vd] : fd) {
        norm_d_sq += static_cast<double>(vd) * static_cast<double>(vd);
    }

    const double est_ip = a.inner_product(b);
    const double rel_err = std::abs(est_ip - true_ip) / true_ip;
    EXPECT_LT(rel_err, 0.05) << "true_ip=" << true_ip << " est_ip=" << est_ip;

    // Orthogonal streams: true inner product is 0; additive error <= 0.05 * ||a||_2 * ||d||_2
    const double est_orth = a.inner_product(disjoint);
    const double scale = std::sqrt(norm_a_sq * norm_d_sq);
    EXPECT_LT(std::abs(est_orth), 0.05 * scale) << "est_orth=" << est_orth << " scale=" << scale;
    EXPECT_DOUBLE_EQ(a.inner_product(b), b.inner_product(a));
}

// ============================================================================
// Slice 5: 10^6 Randomized Unbiasedness Verification & L2 vs Count-Min Sketch
// ============================================================================

TEST(CountSketchTest, MathematicalUnbiasednessOverOneMillionExperiments) {
    constexpr std::size_t kTrials = 1000000;
    constexpr int64_t kTrueFreq = 50;
    // All-positive colliding background items: a biased sketch (e.g., Count-Min) would exhibit
    // a large systematic positive bias, whereas CountSketch must have E[est - true] ~= 0.
    constexpr std::array<int64_t, 8> kBgWeights = {30, 25, 20, 15, 12, 10, 8, 5};

    double sum_err_pow2 = 0.0;
    double sum_sq_err_pow2 = 0.0;

    for (std::size_t t = 0; t < kTrials; ++t) {
        const uint64_t trial_seed = detail::splitmix64(static_cast<uint64_t>(t) + 0x13579BDFULL);
        CountSketch<uint64_t, 5, 16> cs(trial_seed);

        cs.update(0ULL, kTrueFreq);
        for (std::size_t i = 0; i < kBgWeights.size(); ++i) {
            cs.update(static_cast<uint64_t>(i + 1), kBgWeights[i]);
        }

        const double err = static_cast<double>(cs.estimate(0ULL) - kTrueFreq);
        sum_err_pow2 += err;
        sum_sq_err_pow2 += err * err;
    }

    const double mean_bias = sum_err_pow2 / static_cast<double>(kTrials);
    const double variance =
        (sum_sq_err_pow2 / static_cast<double>(kTrials)) - (mean_bias * mean_bias);
    const double std_err = std::sqrt(std::max(0.0, variance) / static_cast<double>(kTrials));

    // Mean bias must be tightly centered at 0 (within 5 standard errors and < 0.05 absolute).
    EXPECT_LT(std::abs(mean_bias), 0.05) << "mean_bias=" << mean_bias << " std_err=" << std_err;
    EXPECT_LT(std::abs(mean_bias), 5.0 * std_err)
        << "mean_bias=" << mean_bias << " std_err=" << std_err;
}

TEST(CountSketchTest, UnbiasednessForNonPowerOfTwoWidthAndEvenDepth) {
    // Verifies Lemire fastrange32 bucket mapping has zero correlation with bit-63 Rademacher sign
    // and that even-depth round-half-to-even midpoint preserves zero bias even for odd weights.
    constexpr std::size_t kTrials = 100000;
    constexpr int64_t kTrueFreq = 41;
    constexpr std::array<int64_t, 6> kBgWeights = {27, 21, 17, 13, 9, 5};

    double sum_err_odd_nonpow2 = 0.0;
    double sum_err_even_nonpow2 = 0.0;
    double sum_err_depth2_unit = 0.0;

    for (std::size_t t = 0; t < kTrials; ++t) {
        const uint64_t trial_seed = detail::splitmix64(static_cast<uint64_t>(t) + 0x2468ACE1ULL);
        CountSketch<uint64_t, 5, 17> cs_odd(trial_seed);
        CountSketch<uint64_t, 4, 17> cs_even(trial_seed);
        CountSketch<uint64_t, 2, 2> cs_d2(trial_seed);

        cs_odd.update(100ULL, kTrueFreq);
        cs_even.update(100ULL, kTrueFreq);
        for (std::size_t i = 0; i < kBgWeights.size(); ++i) {
            const uint64_t key = 200ULL + static_cast<uint64_t>(i);
            cs_odd.update(key, kBgWeights[i]);
            cs_even.update(key, kBgWeights[i]);
        }

        // Depth=2, Width=2, f(0)=0, single unit background item: tests (-1,0) and (0,1) tie pairs
        cs_d2.update(1ULL, 1);

        sum_err_odd_nonpow2 += static_cast<double>(cs_odd.estimate(100ULL) - kTrueFreq);
        sum_err_even_nonpow2 += static_cast<double>(cs_even.estimate(100ULL) - kTrueFreq);
        sum_err_depth2_unit += static_cast<double>(cs_d2.estimate(0ULL));
    }

    EXPECT_LT(std::abs(sum_err_odd_nonpow2 / static_cast<double>(kTrials)), 0.15);
    EXPECT_LT(std::abs(sum_err_even_nonpow2 / static_cast<double>(kTrials)), 0.15);
    EXPECT_LT(std::abs(sum_err_depth2_unit / static_cast<double>(kTrials)), 0.02);
}

TEST(CountSketchTest, L2ErrorAdvantageAndZeroBiasVsCountMinOnSkewedStream) {
    // Matched memory (~40 KB): CountSketch<5, 2048> vs standard CountMinSketch(eps=e/2048, d=5)
    CountSketch<uint64_t, 5, 2048> cs;
    CountMinSketch<uint64_t, uint32_t> cms(std::exp(1.0) / 2048.0, std::exp(-4.5), false);

    constexpr std::size_t kUniverse = 20000;
    constexpr std::size_t kStreamLen = 150000;
    ZipfSampler zipf(kUniverse, 0.9); // Heavy tail inflates ||A||_1 >> ||A||_2

    std::unordered_map<uint64_t, int64_t> exact;
    exact.reserve(kUniverse);
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (std::size_t i = 0; i < kStreamLen; ++i) {
        const uint64_t k = zipf.sample(rng);
        cs.update(k, 1);
        cms.add(k, 1);
        exact[k] += 1;
    }

    double sum_signed_err_cs = 0.0;
    double sum_signed_err_cms = 0.0;
    double sum_abs_err_cs = 0.0;
    double sum_abs_err_cms = 0.0;

    double l2_sq = 0.0;
    for (const auto& [k, true_f] : exact) {
        const double d = static_cast<double>(true_f);
        l2_sq += d * d;
    }
    const double l2_norm = std::sqrt(l2_sq);
    // For w = 2048, Chebyshev bound with c = 8 gives eps = sqrt(8 / 2048) = 1/16 = 0.0625
    const double l2_error_bound = std::sqrt(8.0 / 2048.0) * l2_norm;
    std::size_t l2_violations = 0;

    for (const auto& [k, true_f] : exact) {
        const double err_cs = static_cast<double>(cs.estimate(k) - true_f);
        const double err_cms = static_cast<double>(cms.estimate(k)) - static_cast<double>(true_f);
        if (std::abs(err_cs) > l2_error_bound) {
            ++l2_violations;
        }
        sum_signed_err_cs += err_cs;
        sum_signed_err_cms += err_cms;
        sum_abs_err_cs += std::abs(err_cs);
        sum_abs_err_cms += std::abs(err_cms);
    }

    const double n = static_cast<double>(exact.size());
    const double mean_signed_cs = sum_signed_err_cs / n;
    const double mean_signed_cms = sum_signed_err_cms / n;
    const double mae_cs = sum_abs_err_cs / n;
    const double mae_cms = sum_abs_err_cms / n;
    const double empirical_l2_failure_rate = static_cast<double>(l2_violations) / n;

    // CountSketch satisfies l2-norm error guarantee, has near-zero signed bias, and substantially
    // lower MAE than standard Count-Min on heavy-tailed distributions because ||A||_2 << ||A||_1.
    EXPECT_LT(empirical_l2_failure_rate, 0.02);
    EXPECT_LT(std::abs(mean_signed_cs), std::abs(mean_signed_cms) * 0.1);
    EXPECT_LT(mae_cs, mae_cms * 0.65)
        << "mae_cs=" << mae_cs << " mae_cms=" << mae_cms << " mean_signed_cs=" << mean_signed_cs
        << " mean_signed_cms=" << mean_signed_cms;
}

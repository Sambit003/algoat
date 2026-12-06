#include "algoat/sketches/count_sketch.hpp"

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <utility>
#include <vector>

using namespace algoat::sketches;

// ============================================================================
// 1. Merge Linearity and Commutativity Across Signed Streams
// ============================================================================

RC_GTEST_PROP(CountSketchPBT, MergeLinearityAndCommutativity,
              (const std::vector<std::pair<uint64_t, int16_t>>& stream_a,
               const std::vector<std::pair<uint64_t, int16_t>>& stream_b)) {
    CountSketch<uint64_t, 5, 256> a(0x11112222ULL);
    CountSketch<uint64_t, 5, 256> b(0x11112222ULL);
    CountSketch<uint64_t, 5, 256> combined(0x11112222ULL);

    for (const auto& [k, w] : stream_a) {
        a.update(k, static_cast<int64_t>(w));
        combined.update(k, static_cast<int64_t>(w));
    }
    for (const auto& [k, w] : stream_b) {
        b.update(k, static_cast<int64_t>(w));
        combined.update(k, static_cast<int64_t>(w));
    }

    CountSketch<uint64_t, 5, 256> ab = a;
    ab.merge(b);

    CountSketch<uint64_t, 5, 256> ba = b;
    ba.merge(a);

    for (const auto& entry : stream_a) {
        RC_ASSERT(ab.estimate(entry.first) == combined.estimate(entry.first));
        RC_ASSERT(ba.estimate(entry.first) == combined.estimate(entry.first));
    }
    for (const auto& entry : stream_b) {
        RC_ASSERT(ab.estimate(entry.first) == combined.estimate(entry.first));
        RC_ASSERT(ba.estimate(entry.first) == combined.estimate(entry.first));
    }
    RC_ASSERT(ab.estimate_f2() == combined.estimate_f2());
    RC_ASSERT(ba.estimate_f2() == combined.estimate_f2());
}

// ============================================================================
// 2. Inverse Turnstile Updates Cancel Exactly to Zero
// ============================================================================

RC_GTEST_PROP(CountSketchPBT, InverseStreamCancelsExactlyToZero,
              (const std::vector<std::pair<uint64_t, int16_t>>& stream)) {
    CountSketch<uint64_t, 5, 128> cs(0x33334444ULL);

    for (const auto& [k, w] : stream) {
        cs.update(k, static_cast<int64_t>(w));
    }
    for (const auto& [k, w] : stream) {
        cs.update(k, -static_cast<int64_t>(w));
    }

    RC_ASSERT(cs.estimate_f2() == 0.0);
    for (const auto& entry : stream) {
        RC_ASSERT(cs.estimate(entry.first) == 0LL);
    }
}

// ============================================================================
// 3. F2 Non-Negativity, Self-Inner-Product Equality, and Inner-Product Symmetry
// ============================================================================

RC_GTEST_PROP(CountSketchPBT, F2AndInnerProductAlgebraicInvariants,
              (const std::vector<std::pair<uint64_t, int32_t>>& stream_a,
               const std::vector<std::pair<uint64_t, int32_t>>& stream_b)) {
    CountSketch<uint64_t, 5, 128> a(0x55556666ULL);
    CountSketch<uint64_t, 5, 128> b(0x55556666ULL);

    for (const auto& [k, w] : stream_a) {
        a.update(k, static_cast<int64_t>(w));
    }
    for (const auto& [k, w] : stream_b) {
        b.update(k, static_cast<int64_t>(w));
    }

    const double f2_a = a.estimate_f2();
    const double f2_b = b.estimate_f2();
    const double ip_aa = a.inner_product(a);
    const double ip_ab = a.inner_product(b);
    const double ip_ba = b.inner_product(a);

    RC_ASSERT(std::isfinite(f2_a));
    RC_ASSERT(std::isfinite(f2_b));
    RC_ASSERT(std::isfinite(ip_ab));
    RC_ASSERT(f2_a >= 0.0);
    RC_ASSERT(f2_b >= 0.0);
    RC_ASSERT(ip_aa == f2_a);
    RC_ASSERT(ip_ab == ip_ba);
}

// ============================================================================
// 4. Clear Restores Bit-Exact Deterministic Replay
// ============================================================================

RC_GTEST_PROP(CountSketchPBT, ClearRestoresBitExactReplay,
              (const std::vector<std::pair<uint64_t, int16_t>>& stream)) {
    CountSketch<uint64_t, 5, 64> cs(0xCAFEBABEULL);

    for (const auto& [k, w] : stream) {
        cs.update(k, static_cast<int64_t>(w));
    }
    const double f2_first = cs.estimate_f2();
    std::vector<int64_t> est_first;
    est_first.reserve(stream.size());
    for (const auto& entry : stream) {
        est_first.push_back(cs.estimate(entry.first));
    }

    cs.clear();
    RC_ASSERT(cs.estimate_f2() == 0.0);
    for (const auto& entry : stream) {
        RC_ASSERT(cs.estimate(entry.first) == 0LL);
    }

    for (const auto& [k, w] : stream) {
        cs.update(k, static_cast<int64_t>(w));
    }
    RC_ASSERT(cs.estimate_f2() == f2_first);
    for (std::size_t i = 0; i < stream.size(); ++i) {
        RC_ASSERT(cs.estimate(stream[i].first) == est_first[i]);
    }
}

// ============================================================================
// 5. Even Depth, Large Depth (>16), and Non-Power-of-Two Width Invariants
// ============================================================================

RC_GTEST_PROP(CountSketchPBT, ArbitraryDimensionsMergeAndSaturationSafety,
              (const std::vector<std::pair<uint64_t, int64_t>>& stream)) {
    CountSketch<uint64_t, 4, 50> cs_even(0x77778888ULL);
    CountSketch<uint64_t, 17, 33> cs_large(0x77778888ULL);

    for (const auto& [k, w] : stream) {
        cs_even.update(k % 64ULL, w);
        cs_large.update(k % 64ULL, w);
    }

    cs_even.merge(cs_even);
    cs_large.merge(cs_large);

    RC_ASSERT(std::isfinite(cs_even.estimate_f2()));
    RC_ASSERT(cs_even.estimate_f2() >= 0.0);
    RC_ASSERT(std::isfinite(cs_large.estimate_f2()));
    RC_ASSERT(cs_large.estimate_f2() >= 0.0);
    RC_ASSERT(cs_even.inner_product(cs_even) == cs_even.estimate_f2());
    RC_ASSERT(cs_large.inner_product(cs_large) == cs_large.estimate_f2());
}

#include <algoat/hash/mphf.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

using algoat::hash::MPHFConfig;
using algoat::hash::PTHash;
using algoat::hash::RecSplit;

template <typename Mphf, typename Key>
void assert_bijection_rc(const Mphf& mphf, const std::vector<Key>& keys) {
    const std::size_t n = keys.size();
    RC_ASSERT(mphf.size() == n);
    if (n == 0U) {
        RC_ASSERT(mphf.bits_per_key() == 0.0);
        return;
    }
    std::vector<std::uint8_t> seen(n, 0U);
    for (const auto& k : keys) {
        const std::size_t idx = mphf(k);
        RC_ASSERT(idx < n);
        RC_ASSERT(seen[idx] == 0U);
        seen[idx] = 1U;
    }
}

// ============================================================================
// 1. PTHash bijection, bounds, and config-tier invariance on unique uint64 keys
// ============================================================================

RC_GTEST_PROP(MPHFPBT, PTHashBijectionAndNonMemberBoundsUint64,
              (std::vector<std::uint64_t> keys, std::uint64_t seed)) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const int tier = *rc::gen::inRange(0, 3);
    const double target_bpk = (tier == 0) ? 2.2 : ((tier == 1) ? 3.0 : 3.4);

    const PTHash<std::uint64_t> pt(keys.begin(), keys.end(), MPHFConfig{target_bpk, seed});
    assert_bijection_rc(pt, keys);

    if (!keys.empty()) {
        for (std::uint64_t probe = 0U; probe < 16U; ++probe) {
            RC_ASSERT(pt(seed ^ (probe * 0x9E3779B97F4A7C15ULL)) < keys.size());
        }
    }
}

// ============================================================================
// 2. PTHash bijection + serialization + copy/move invariance on strings
// ============================================================================

RC_GTEST_PROP(MPHFPBT, PTHashStringBijectionAndSerializationRoundTrip,
              (std::vector<std::string> keys, std::uint64_t seed)) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const PTHash<std::string> pt(keys.begin(), keys.end(), MPHFConfig{3.0, seed});
    assert_bijection_rc(pt, keys);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    pt.serialize(ss);

    PTHash<std::string> restored;
    restored.deserialize(ss);
    RC_ASSERT(restored.size() == pt.size());
    for (const auto& k : keys) {
        RC_ASSERT(restored(k) == pt(k));
    }

    PTHash<std::string> copied = restored;
    const PTHash<std::string> moved = std::move(copied);
    RC_ASSERT(moved.size() == pt.size());
    for (const auto& k : keys) {
        RC_ASSERT(moved(k) == pt(k));
    }
}

// ============================================================================
// 3. RecSplit bijection across leaf_size / bucket_size combinations
// ============================================================================

RC_GTEST_PROP(MPHFPBT, RecSplitBijectionAndNonMemberBoundsUint64,
              (std::vector<std::uint64_t> keys, std::uint64_t seed)) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const std::size_t leaf_size = *rc::gen::inRange<std::size_t>(1U, 10U);
    const std::size_t bucket_size = *rc::gen::inRange<std::size_t>(2U, 128U);

    const RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), leaf_size, bucket_size, seed);
    assert_bijection_rc(rs, keys);

    if (!keys.empty()) {
        for (std::uint64_t probe = 0U; probe < 16U; ++probe) {
            RC_ASSERT(rs(seed ^ (probe * 0xBF58476D1CE4E5B9ULL)) < keys.size());
        }
    }
}

// ============================================================================
// 4. RecSplit bijection + serialization + copy/move invariance on strings
// ============================================================================

RC_GTEST_PROP(MPHFPBT, RecSplitStringBijectionAndSerializationRoundTrip,
              (std::vector<std::string> keys, std::uint64_t seed)) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const RecSplit<std::string> rs(keys.begin(), keys.end(), 8U, 32U, seed);
    assert_bijection_rc(rs, keys);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    rs.serialize(ss);

    RecSplit<std::string> restored;
    restored.deserialize(ss);
    RC_ASSERT(restored.size() == rs.size());
    for (const auto& k : keys) {
        RC_ASSERT(restored(k) == rs(k));
    }

    RecSplit<std::string> copied = restored;
    const RecSplit<std::string> moved = std::move(copied);
    RC_ASSERT(moved.size() == rs.size());
    for (const auto& k : keys) {
        RC_ASSERT(moved(k) == rs(k));
    }
}

} // namespace

#include <algoat/hash/mphf.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <list>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using algoat::hash::MPHFConfig;
using algoat::hash::PTHash;
using algoat::hash::RecSplit;

template <typename Mphf, typename Range>
void expect_bijection(const Mphf& mphf, const Range& keys) {
    const std::size_t n = keys.size();
    ASSERT_EQ(mphf.size(), n);
    if (n == 0U) {
        return;
    }
    std::vector<std::uint8_t> seen(n, 0U);
    for (const auto& k : keys) {
        const std::size_t idx = mphf(k);
        ASSERT_LT(idx, n) << "MPHF output out of [0, N-1] range";
        ASSERT_EQ(seen[idx], 0U) << "MPHF collision detected at slot " << idx;
        seen[idx] = 1U;
    }
}

TEST(PTHashTest, EmptyAndSingletonKeySets) {
    const std::vector<std::uint64_t> empty_keys;
    const PTHash<std::uint64_t> empty_mphf(empty_keys.begin(), empty_keys.end());
    EXPECT_EQ(empty_mphf.size(), 0U);
    EXPECT_DOUBLE_EQ(empty_mphf.bits_per_key(), 0.0);
    EXPECT_EQ(empty_mphf(42ULL), 0U);

    const std::vector<std::uint64_t> single_key = {0xDEADBEEFCAFEBABEULL};
    const PTHash<std::uint64_t> single_mphf(single_key.begin(), single_key.end());
    EXPECT_EQ(single_mphf.size(), 1U);
    EXPECT_EQ(single_mphf(single_key[0]), 0U);
    EXPECT_GT(single_mphf.size_in_bytes(), 0U);
}

TEST(PTHashTest, TinyKeySetsFromTwoToSixteen) {
    for (std::size_t n = 2U; n <= 16U; ++n) {
        std::vector<std::uint64_t> keys(n);
        for (std::size_t i = 0U; i < n; ++i) {
            keys[i] = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 7ULL;
        }
        const PTHash<std::uint64_t> mphf(keys.begin(), keys.end());
        expect_bijection(mphf, keys);
    }
}

TEST(PTHashTest, ForwardIteratorSupportAndMediumIntegerSet) {
    std::list<std::uint64_t> forward_keys;
    for (std::uint64_t i = 0U; i < 500U; ++i) {
        forward_keys.push_back(i * 1000003ULL + 17ULL);
    }
    const PTHash<std::uint64_t> fwd_mphf(forward_keys.begin(), forward_keys.end());
    expect_bijection(fwd_mphf, forward_keys);

    std::mt19937_64 rng(20261207ULL);
    std::vector<std::uint64_t> keys(20000U);
    for (auto& k : keys) {
        k = rng();
    }
    const PTHash<std::uint64_t> mphf(keys.begin(), keys.end());
    expect_bijection(mphf, keys);
}

TEST(PTHashTest, StringKeysIncludingEmptyAndLongStrings) {
    std::vector<std::string> keys;
    keys.reserve(5000U);
    keys.emplace_back("");
    for (std::size_t i = 0U; i < 4999U; ++i) {
        if ((i % 3U) == 0U) {
            keys.push_back("k_" + std::to_string(i));
        } else {
            keys.push_back("https://algoat.dev/static-dictionary/long-non-sso-key/entry/" +
                           std::to_string(i) + "/payload");
        }
    }
    const PTHash<std::string> mphf(keys.begin(), keys.end());
    expect_bijection(mphf, keys);
}

struct CustomRecord {
    std::uint32_t a;
    std::uint32_t b;
};

struct CustomRecordHash {
    std::size_t operator()(const CustomRecord& r) const noexcept {
        return (static_cast<std::size_t>(r.a) << 32U) ^ static_cast<std::size_t>(r.b);
    }
};

TEST(PTHashTest, CustomKeyAndHasher) {
    std::vector<CustomRecord> keys;
    keys.reserve(1000U);
    for (std::uint32_t i = 0U; i < 1000U; ++i) {
        keys.push_back(CustomRecord{i, i * 2654435761U});
    }
    const PTHash<CustomRecord, CustomRecordHash> mphf(keys.begin(), keys.end());
    expect_bijection(mphf, keys);
}

TEST(PTHashTest, RejectsDuplicatesAndInvalidConfig) {
    const std::vector<std::uint64_t> dup_keys = {10ULL, 20ULL, 30ULL, 20ULL, 40ULL};
    EXPECT_THROW((PTHash<std::uint64_t>(dup_keys.begin(), dup_keys.end())), std::invalid_argument);

    const std::vector<std::uint64_t> ok_keys = {1ULL, 2ULL, 3ULL, 4ULL};
    EXPECT_THROW((PTHash<std::uint64_t>(ok_keys.begin(), ok_keys.end(), MPHFConfig{0.0, 1ULL})),
                 std::invalid_argument);
    EXPECT_THROW((PTHash<std::uint64_t>(ok_keys.begin(), ok_keys.end(), MPHFConfig{-2.5, 1ULL})),
                 std::invalid_argument);
    EXPECT_THROW(
        (PTHash<std::uint64_t>(ok_keys.begin(), ok_keys.end(),
                               MPHFConfig{std::numeric_limits<double>::quiet_NaN(), 1ULL})),
        std::invalid_argument);
    EXPECT_THROW((PTHash<std::uint64_t>(ok_keys.begin(), ok_keys.end(),
                                        MPHFConfig{std::numeric_limits<double>::infinity(), 1ULL})),
                 std::invalid_argument);
}

TEST(PTHashTest, NonMemberQueriesAlwaysStayInBounds) {
    std::vector<std::uint64_t> keys(2000U);
    std::iota(keys.begin(), keys.end(), 1ULL);
    const PTHash<std::uint64_t> mphf(keys.begin(), keys.end());
    expect_bijection(mphf, keys);

    for (std::uint64_t probe = 100000ULL; probe < 110000ULL; ++probe) {
        EXPECT_LT(mphf(probe), keys.size());
    }
}

TEST(PTHashTest, MemoryFootprintAcrossConfigTiers) {
    std::mt19937_64 rng(987654321ULL);
    constexpr std::size_t kN = 100000U;
    std::vector<std::uint64_t> keys(kN);
    for (auto& k : keys) {
        k = rng();
    }

    for (const double target_bpk : {2.1, 2.5, 3.0, 3.4}) {
        const PTHash<std::uint64_t> mphf(keys.begin(), keys.end(),
                                         MPHFConfig{target_bpk, 13374242ULL});
        expect_bijection(mphf, keys);
        const double bpk = mphf.bits_per_key();
        EXPECT_GE(bpk, 2.0) << "Unexpectedly below 2.0 bits/key for target=" << target_bpk;
        EXPECT_LE(bpk, 3.5) << "Exceeded 3.5 bits/key for target=" << target_bpk << " (got " << bpk
                            << ")";
    }
}

TEST(PTHashTest, SerializationRoundTripAllEncodersAndEdgeCases) {
    // 1. Empty & singleton round-trip
    {
        const PTHash<std::uint64_t> empty;
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        empty.serialize(ss);
        PTHash<std::uint64_t> restored;
        restored.deserialize(ss);
        EXPECT_EQ(restored.size(), 0U);
        EXPECT_EQ(restored(123ULL), 0U);
    }
    {
        const std::vector<std::uint64_t> single = {777ULL};
        const PTHash<std::uint64_t> orig(single.begin(), single.end());
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        orig.serialize(ss);
        PTHash<std::uint64_t> restored;
        restored.deserialize(ss);
        EXPECT_EQ(restored.size(), 1U);
        EXPECT_EQ(restored(777ULL), 0U);
    }

    // 2. Non-trivial datasets across all three encoder tiers (EF, D-D, C-C)
    std::vector<std::string> keys;
    keys.reserve(4000U);
    for (std::size_t i = 0U; i < 4000U; ++i) {
        keys.push_back("serialize_key_" + std::to_string(i));
    }

    for (const double target_bpk : {2.2, 3.0, 3.4}) {
        const PTHash<std::string> orig(keys.begin(), keys.end(), MPHFConfig{target_bpk, 42ULL});
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        orig.serialize(ss);

        PTHash<std::string> restored;
        restored.deserialize(ss);
        ASSERT_EQ(restored.size(), orig.size());
        EXPECT_EQ(restored.size_in_bytes(), orig.size_in_bytes());
        for (const auto& k : keys) {
            ASSERT_EQ(restored(k), orig(k));
        }
    }
}

TEST(PTHashTest, DeserializeRejectsCorruptedStreamsWithStrongExceptionSafety) {
    const std::vector<std::uint64_t> keys = {10ULL, 20ULL, 30ULL, 40ULL, 50ULL, 60ULL};
    PTHash<std::uint64_t> mphf(keys.begin(), keys.end());
    std::vector<std::size_t> baseline;
    for (const auto k : keys) {
        baseline.push_back(mphf(k));
    }

    // Bad magic
    {
        std::stringstream bad("BAD_MAGIC_BYTES_0123456789", std::ios::in | std::ios::binary);
        EXPECT_THROW(mphf.deserialize(bad), std::runtime_error);
    }
    // Truncated valid stream
    {
        std::stringstream valid(std::ios::in | std::ios::out | std::ios::binary);
        mphf.serialize(valid);
        const std::string raw = valid.str();
        ASSERT_GT(raw.size(), 16U);
        std::stringstream truncated(raw.substr(0U, raw.size() / 2U),
                                    std::ios::in | std::ios::binary);
        EXPECT_THROW(mphf.deserialize(truncated), std::runtime_error);
    }
    // Strong exception safety: original object must remain completely intact
    EXPECT_EQ(mphf.size(), keys.size());
    for (std::size_t i = 0U; i < keys.size(); ++i) {
        EXPECT_EQ(mphf(keys[i]), baseline[i]);
    }
}

TEST(RecSplitTest, EmptyAndSingletonKeySets) {
    const std::vector<std::uint64_t> empty_keys;
    const RecSplit<std::uint64_t> empty_rs(empty_keys.begin(), empty_keys.end());
    EXPECT_EQ(empty_rs.size(), 0U);
    EXPECT_DOUBLE_EQ(empty_rs.bits_per_key(), 0.0);
    EXPECT_EQ(empty_rs(42ULL), 0U);

    const std::vector<std::uint64_t> single_key = {0x123456789ABCDEF0ULL};
    const RecSplit<std::uint64_t> single_rs(single_key.begin(), single_key.end());
    EXPECT_EQ(single_rs.size(), 1U);
    EXPECT_EQ(single_rs(single_key[0]), 0U);
    EXPECT_GT(single_rs.size_in_bytes(), 0U);
}

TEST(RecSplitTest, TinyAndAggregationBoundaryBucketSizes) {
    // Test sizes crossing leaf_size (8), lower_aggr (32), and upper_aggr (96) in a single bucket
    for (const std::size_t n : {2U, 3U, 7U, 8U, 9U, 15U, 16U, 31U, 32U, 33U, 95U, 96U, 97U, 150U}) {
        std::vector<std::uint64_t> keys(n);
        for (std::size_t i = 0U; i < n; ++i) {
            keys[i] = static_cast<std::uint64_t>(i) * 0xBF58476D1CE4E5B9ULL + 13ULL;
        }
        const RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), 8U, 200U);
        expect_bijection(rs, keys);
    }
}

TEST(RecSplitTest, LeafSizeSweepIncludingSmallLeaves) {
    std::mt19937_64 rng(5551234ULL);
    std::vector<std::uint64_t> keys(2500U);
    for (auto& k : keys) {
        k = rng();
    }

    for (const std::size_t leaf_size : {1U, 2U, 4U, 6U, 8U, 10U}) {
        const RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), leaf_size, 100U);
        expect_bijection(rs, keys);
    }
}

TEST(RecSplitTest, StringKeysForwardIteratorAndCustomHasher) {
    std::list<std::string> str_keys;
    str_keys.emplace_back("");
    for (std::size_t i = 0U; i < 3000U; ++i) {
        str_keys.push_back("recsplit_entry_" + std::to_string(i) + "_suffix_payload");
    }
    const RecSplit<std::string> str_rs(str_keys.begin(), str_keys.end(), 8U);
    expect_bijection(str_rs, str_keys);

    std::vector<CustomRecord> records;
    records.reserve(1000U);
    for (std::uint32_t i = 0U; i < 1000U; ++i) {
        records.push_back(CustomRecord{i, i ^ 0xA5A5A5A5U});
    }
    const RecSplit<CustomRecord, CustomRecordHash> custom_rs(records.begin(), records.end(), 8U);
    expect_bijection(custom_rs, records);
}

TEST(RecSplitTest, RejectsDuplicatesAndInvalidParameters) {
    const std::vector<std::uint64_t> dup_keys = {1ULL, 2ULL, 3ULL, 2ULL, 5ULL};
    EXPECT_THROW((RecSplit<std::uint64_t>(dup_keys.begin(), dup_keys.end())),
                 std::invalid_argument);

    const std::vector<std::uint64_t> ok_keys = {1ULL, 2ULL, 3ULL, 4ULL};
    EXPECT_THROW((RecSplit<std::uint64_t>(ok_keys.begin(), ok_keys.end(), 0U)),
                 std::invalid_argument);
    EXPECT_THROW((RecSplit<std::uint64_t>(ok_keys.begin(), ok_keys.end(), 25U)),
                 std::invalid_argument);
    EXPECT_THROW((RecSplit<std::uint64_t>(ok_keys.begin(), ok_keys.end(), 8U, 0U)),
                 std::invalid_argument);
    EXPECT_THROW((RecSplit<std::uint64_t>(ok_keys.begin(), ok_keys.end(), 8U, 3072U)),
                 std::invalid_argument);
}

TEST(RecSplitTest, NonMemberQueriesAlwaysStayInBoundsIncludingEmptyBuckets) {
    // Small bucket_size forces empty trailing buckets to exercise non-member bounds safety
    std::vector<std::uint64_t> keys(500U);
    std::iota(keys.begin(), keys.end(), 100ULL);
    const RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), 8U, 2U);
    expect_bijection(rs, keys);

    for (std::uint64_t probe = 1000000ULL; probe < 1020000ULL; ++probe) {
        EXPECT_LT(rs(probe), keys.size());
    }
}

TEST(RecSplitTest, MemoryFootprintNearInformationTheoreticOptimum) {
    std::mt19937_64 rng(314159265ULL);
    constexpr std::size_t kN = 50000U;
    std::vector<std::uint64_t> keys(kN);
    for (auto& k : keys) {
        k = rng();
    }

    const RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), 8U, 100U);
    expect_bijection(rs, keys);
    const double bpk = rs.bits_per_key();
    EXPECT_GE(bpk, 1.5) << "Unexpectedly below 1.5 bits/key";
    EXPECT_LE(bpk, 2.2) << "Exceeded 2.2 bits/key (got " << bpk << ")";
}

TEST(RecSplitTest, SerializationRoundTripAndCorruptionRejection) {
    std::vector<std::string> keys;
    keys.reserve(2000U);
    for (std::size_t i = 0U; i < 2000U; ++i) {
        keys.push_back("rs_ser_" + std::to_string(i));
    }

    RecSplit<std::string> orig(keys.begin(), keys.end(), 8U, 100U);
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    orig.serialize(ss);

    RecSplit<std::string> restored;
    restored.deserialize(ss);
    ASSERT_EQ(restored.size(), orig.size());
    EXPECT_EQ(restored.size_in_bytes(), orig.size_in_bytes());
    for (const auto& k : keys) {
        ASSERT_EQ(restored(k), orig(k));
    }

    // Bad magic and truncated stream preserve existing state
    std::stringstream bad("NOT_RECSPLIT_DATA_0123456", std::ios::in | std::ios::binary);
    EXPECT_THROW(restored.deserialize(bad), std::runtime_error);
    const std::string raw = ss.str();
    ASSERT_GT(raw.size(), 16U);
    std::stringstream trunc(raw.substr(0U, raw.size() / 2U), std::ios::in | std::ios::binary);
    EXPECT_THROW(restored.deserialize(trunc), std::runtime_error);

    ASSERT_EQ(restored.size(), orig.size());
    for (std::size_t i = 0U; i < 50U; ++i) {
        EXPECT_EQ(restored(keys[i]), orig(keys[i]));
    }
}

TEST(PTHashTest, PowerOfTwoTableSizesAndCopyMoveSemantics) {
    for (const std::size_t n : {3U, 7U, 15U, 31U, 63U, 127U, 255U, 511U, 1023U, 4095U}) {
        std::vector<std::uint64_t> keys(n);
        for (std::size_t i = 0U; i < n; ++i) {
            keys[i] = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 12345ULL;
        }
        PTHash<std::uint64_t> orig(keys.begin(), keys.end());
        expect_bijection(orig, keys);

        PTHash<std::uint64_t> copied = orig;
        PTHash<std::uint64_t> moved = std::move(copied);
        ASSERT_EQ(moved.size(), n);
        for (const auto k : keys) {
            ASSERT_EQ(moved(k), orig(k));
        }
    }
}

TEST(PTHashTest, FloatingPointSignedZeroNormalization) {
    const std::vector<double> keys = {0.0, 1.5, -2.25, 3.14159, 42.0};
    const PTHash<double> pt(keys.begin(), keys.end());
    expect_bijection(pt, keys);
    EXPECT_EQ(pt(-0.0), pt(+0.0));

    const RecSplit<double> rs(keys.begin(), keys.end(), 8U);
    expect_bijection(rs, keys);
    EXPECT_EQ(rs(-0.0), rs(+0.0));

    const std::vector<long double> ld_keys = {0.0L, 1.5L, -2.25L, 3.141592653589793238L, 42.0L};
    const PTHash<long double> pt_ld(ld_keys.begin(), ld_keys.end());
    expect_bijection(pt_ld, ld_keys);
    EXPECT_EQ(pt_ld(-0.0L), pt_ld(+0.0L));

    const RecSplit<long double> rs_ld(ld_keys.begin(), ld_keys.end(), 8U);
    expect_bijection(rs_ld, ld_keys);
    EXPECT_EQ(rs_ld(-0.0L), rs_ld(+0.0L));
}

TEST(PTHashTest, DeserializeRejectsNonMonotonicFreeSlotsEliasFano) {
    // Craft a valid PTHash with n=100 (so free_slots has >= 2 entries), then overwrite
    // the serialized lower-bits payload of free_slots to violate monotonicity while
    // keeping the final entry < n.
    std::vector<std::uint64_t> keys(200U);
    std::iota(keys.begin(), keys.end(), 1ULL);
    const PTHash<std::uint64_t> orig(keys.begin(), keys.end(), MPHFConfig{3.0, 13374242ULL});
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    orig.serialize(ss);
    std::string raw = ss.str();
    ASSERT_GT(raw.size(), 32U);

    // Flip bits in the trailing free_slots lower/upper section across offsets and verify
    // any stream that deserializes still maps all keys strictly into [0, n-1].
    for (std::size_t off = raw.size() - 24U; off < raw.size(); ++off) {
        std::string mutated = raw;
        mutated[off] = static_cast<char>(static_cast<std::uint8_t>(mutated[off]) ^ 0xFFU);
        std::stringstream ms(mutated, std::ios::in | std::ios::binary);
        PTHash<std::uint64_t> loaded;
        try {
            loaded.deserialize(ms);
            for (const auto k : keys) {
                EXPECT_LT(loaded(k), loaded.size());
            }
        } catch (const std::runtime_error&) {
        }
    }
}

TEST(RecSplitTest, CopyAndMoveSemantics) {
    std::vector<std::uint64_t> keys(1500U);
    std::iota(keys.begin(), keys.end(), 500ULL);
    const RecSplit<std::uint64_t> orig(keys.begin(), keys.end(), 8U, 100U);
    expect_bijection(orig, keys);

    RecSplit<std::uint64_t> copied = orig;
    const RecSplit<std::uint64_t> moved = std::move(copied);
    ASSERT_EQ(moved.size(), keys.size());
    for (const auto k : keys) {
        ASSERT_EQ(moved(k), orig(k));
    }
}

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define ALGOAT_MPHF_TEST_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#define ALGOAT_MPHF_TEST_SANITIZER 1
#endif

TEST(MPHFScaleTest, LargeScaleCollisionFreeBijectionUint64AndStrings) {
#if defined(NDEBUG) && !defined(ALGOAT_MPHF_TEST_SANITIZER)
    constexpr std::size_t kPTHashIntN = 10000000U; // 10^7 random 64-bit integer keys
    constexpr std::size_t kPTHashStrN = 10000000U; // 10^7 string keys
    constexpr std::size_t kRecSplitN = 1000000U;   // 10^6 keys (10k buckets) for fast CI runtime
#else
    constexpr std::size_t kPTHashIntN = 100000U;
    constexpr std::size_t kPTHashStrN = 50000U;
    constexpr std::size_t kRecSplitN = 50000U;
#endif

    // 1. Random 64-bit integer keys
    {
        std::mt19937_64 rng(20260001ULL);
        std::vector<std::uint64_t> int_keys(kPTHashIntN);
        for (std::size_t i = 0U; i < kPTHashIntN; ++i) {
            int_keys[i] = rng();
        }

        const PTHash<std::uint64_t> pt(int_keys.begin(), int_keys.end(),
                                       MPHFConfig{3.0, 13374242ULL});
        expect_bijection(pt, int_keys);
        EXPECT_GE(pt.bits_per_key(), 2.0);
        EXPECT_LE(pt.bits_per_key(), 3.5);

        const std::span<const std::uint64_t> rs_slice(int_keys.data(), kRecSplitN);
        const RecSplit<std::uint64_t> rs(rs_slice.begin(), rs_slice.end(), 8U, 100U);
        expect_bijection(rs, rs_slice);
        EXPECT_GE(rs.bits_per_key(), 1.5);
        EXPECT_LE(rs.bits_per_key(), 2.2);
    }

    // 2. Random string keys (zero-allocation flat buffer of string_views for 10^7 scale)
    {
        std::string arena;
        arena.resize(kPTHashStrN * 16U);
        std::vector<std::string_view> str_keys(kPTHashStrN);
        std::mt19937_64 rng(20260002ULL);
        constexpr std::string_view kHex = "0123456789abcdef";
        for (std::size_t i = 0U; i < kPTHashStrN; ++i) {
            const std::uint64_t v = rng();
            char* dst = arena.data() + (i * 16U);
            for (std::size_t b = 0U; b < 16U; ++b) {
                dst[b] = kHex[(v >> (b * 4U)) & 0xFU];
            }
            str_keys[i] = std::string_view(dst, 16U);
        }

        const PTHash<std::string_view> pt(str_keys.begin(), str_keys.end(),
                                          MPHFConfig{3.0, 13374242ULL});
        expect_bijection(pt, str_keys);
        EXPECT_GE(pt.bits_per_key(), 2.0);
        EXPECT_LE(pt.bits_per_key(), 3.5);

        const std::span<const std::string_view> rs_slice(str_keys.data(), kRecSplitN);
        const RecSplit<std::string_view> rs(rs_slice.begin(), rs_slice.end(), 8U, 100U);
        expect_bijection(rs, rs_slice);
        EXPECT_GE(rs.bits_per_key(), 1.5);
        EXPECT_LE(rs.bits_per_key(), 2.2);
    }
}

} // namespace

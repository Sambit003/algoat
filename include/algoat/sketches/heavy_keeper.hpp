#pragma once

#include "algoat/sketches/detail/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__SSE4_1__) && !defined(ALGOAT_HEAVY_KEEPER_SCALAR_ONLY)
#include <smmintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ALGOAT_HK_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define ALGOAT_HK_NOINLINE __declspec(noinline)
#else
#define ALGOAT_HK_NOINLINE
#endif

namespace algoat::sketches {

namespace detail {

[[nodiscard]] inline uint64_t hk_mulhi_u64(uint64_t lhs, uint64_t rhs) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<__uint128_t>(lhs) * rhs) >> 64);
#else
    const uint64_t lhs_hi = lhs >> 32;
    const uint64_t lhs_lo = static_cast<uint32_t>(lhs);
    const uint64_t rhs_hi = rhs >> 32;
    const uint64_t rhs_lo = static_cast<uint32_t>(rhs);
    const uint64_t prod_hi = lhs_hi * rhs_hi;
    const uint64_t mid0 = lhs_hi * rhs_lo;
    const uint64_t mid1 = rhs_hi * lhs_lo;
    const uint64_t prod_lo = lhs_lo * rhs_lo;
    const uint64_t sum0 = prod_lo + (mid0 << 32);
    uint64_t carry = sum0 < prod_lo ? 1ULL : 0ULL;
    const uint64_t sum1 = sum0 + (mid1 << 32);
    carry += sum1 < sum0 ? 1ULL : 0ULL;
    return prod_hi + (mid0 >> 32) + (mid1 >> 32) + carry;
#endif
}

[[nodiscard]] constexpr uint32_t hk_prob_to_u32(double probability) noexcept {
    if (!(probability > 0.0)) {
        return 0U;
    }
    if (probability >= 1.0) {
        return std::numeric_limits<uint32_t>::max();
    }
    constexpr double kTwoPow32 = 4294967296.0;
    const double scaled = probability * kTwoPow32;
    if (!(scaled < kTwoPow32)) {
        return std::numeric_limits<uint32_t>::max();
    }
    if (scaled <= 0.0) {
        return 0U;
    }
    return static_cast<uint32_t>(scaled);
}

[[nodiscard]] constexpr double hk_pow_inv_constexpr(double base, std::size_t exp) noexcept {
    double res = 1.0;
    double factor = base;
    while (exp > 0) {
        if ((exp & 1U) != 0U) {
            res *= factor;
        }
        factor *= factor;
        exp >>= 1;
    }
    return 1.0 / res;
}

inline constexpr std::size_t kHeavyKeeperDefaultCutoff = 289;

[[nodiscard]] constexpr std::array<uint32_t, kHeavyKeeperDefaultCutoff>
hk_make_default_decay_lut() noexcept {
    std::array<uint32_t, kHeavyKeeperDefaultCutoff> lut{};
    for (std::size_t idx = 0; idx < kHeavyKeeperDefaultCutoff; ++idx) {
        lut[idx] = hk_prob_to_u32(hk_pow_inv_constexpr(1.08, idx));
    }
    return lut;
}

inline constexpr std::array<uint32_t, kHeavyKeeperDefaultCutoff> kHeavyKeeperDefaultLut =
    hk_make_default_decay_lut();

struct HeavyKeeperDecayLut {
    static constexpr std::size_t kLoSize = 1024;
    static constexpr std::size_t kLoMask = kLoSize - 1;
    static constexpr std::size_t kHiSize = 64;
    static constexpr uint32_t kMaxCounterRange = 65536U;

    std::vector<uint32_t> lo;
    std::vector<uint32_t> hi;
    uint32_t zero_cutoff{0};

    explicit HeavyKeeperDecayLut(double base) {
        lo.reserve(kLoSize);
        zero_cutoff = static_cast<uint32_t>(kLoSize);
        for (std::size_t idx = 0; idx < kLoSize; ++idx) {
            const uint32_t threshold = hk_prob_to_u32(std::pow(base, -static_cast<double>(idx)));
            if (threshold == 0U) {
                zero_cutoff = static_cast<uint32_t>(idx);
                break;
            }
            lo.push_back(threshold);
        }

        if (lo.size() == kLoSize) {
            hi.reserve(kHiSize);
            zero_cutoff = kMaxCounterRange;
            for (std::size_t block = 0; block < kHiSize; ++block) {
                const uint32_t threshold =
                    hk_prob_to_u32(std::pow(base, -static_cast<double>(block * kLoSize)));
                if (threshold == 0U) {
                    zero_cutoff = static_cast<uint32_t>(block * kLoSize);
                    break;
                }
                hi.push_back(threshold);
            }
            if (!hi.empty()) {
                const std::size_t last_block = hi.size() - 1;
                const uint64_t hi_val = hi[last_block];
                for (std::size_t rem = 0; rem < kLoSize; ++rem) {
                    const uint32_t product = static_cast<uint32_t>((hi_val * lo[rem]) >> 32);
                    if (product == 0U) {
                        zero_cutoff = static_cast<uint32_t>(last_block * kLoSize + rem);
                        break;
                    }
                }
            }
        }
    }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return lo.capacity() * sizeof(uint32_t) + hi.capacity() * sizeof(uint32_t);
    }
};

} // namespace detail

/**
 * @brief HeavyKeeper: Exponential-Decay Top-K Elephant Flow Detector (Gong, Yang et al.,
 *        USENIX ATC 2018; Yang et al., IEEE/ACM ToN 2019).
 *
 * Implements cache-local HeavyKeeper with Minimum-Decay (ToN '19 Algorithm 2) over Width
 * contiguous Depth-way bucket groups (4 bytes per bucket: 16-bit fingerprint + 16-bit saturating
 * counter; strict D * W * 4 bytes table footprint), coupled with a zero-allocation indexed
 * min-heap tracking the Top-K heavy hitters with full 64-bit frequency accumulation.
 *
 * The min-heap and bucket table are maintained as disjoint sets: monitored Top-K keys accumulate
 * exact 64-bit increments in the min-heap, while unmonitored candidates compete in the bucket
 * table via exponential decay (P_decay = b^(-c), default b = 1.08). Promoting a candidate clears
 * its table slot, and evicting the heap root writes its count back into the table.
 *
 * When Depth == 4 and SSE4.1 is available, fingerprint matching, empty-slot detection, and
 * minimum-counter victim selection (`_mm_minpos_epu16`) execute across all 4 buckets in a single
 * 16-byte cache-line load with branchless exponential decay.
 *
 * @note Bucket counters saturate at UINT16_MAX (65,535) to preserve the 4-byte bucket footprint;
 *       monitored Top-K entries accumulate full 64-bit counts in the min-heap. Admission of newly
 *       emerging non-monitored flows assumes heap_min < 65,535.
 *
 * @tparam KeyType Key type (must be supported by detail::hash_item and equality-comparable).
 * @tparam K Maximum number of Top-K heavy hitters tracked (K == 0 enables sketch-only mode).
 * @tparam Depth Number of buckets per group / associative depth (must be > 0).
 * @tparam Width Number of bucket groups (must be > 0).
 */
template <typename KeyType = uint64_t, std::size_t K = 100, std::size_t Depth = 4,
          std::size_t Width = 2048>
class HeavyKeeper {
    static_assert(std::equality_comparable<KeyType>,
                  "HeavyKeeper requires equality-comparable KeyType");
    static_assert(Depth > 0, "HeavyKeeper requires Depth > 0");
    static_assert(Width > 0, "HeavyKeeper requires Width > 0");

public:
    using key_type = KeyType;
    static constexpr double decay_base = 1.08;
    static constexpr uint64_t default_seed = 0x9e3779b97f4a7c15ULL;

    struct HeavyHitter {
        KeyType key{};
        uint64_t estimated_frequency{0};

        bool operator==(const HeavyHitter& other) const noexcept = default;
    };

    explicit HeavyKeeper(double decay_parameter = decay_base, uint64_t seed = default_seed)
        : decay_parameter_(decay_parameter), initial_seed_(seed), rng_state_(seed), table_(Width) {
        if (!std::isfinite(decay_parameter) || decay_parameter <= 1.0) {
            throw std::invalid_argument(
                "HeavyKeeper: decay_parameter must be finite and strictly greater than 1.0");
        }

        if (decay_parameter == decay_base) {
            lut_lo_ = detail::kHeavyKeeperDefaultLut.data();
            lut_hi_ = nullptr;
            zero_cutoff_ = static_cast<uint32_t>(detail::kHeavyKeeperDefaultCutoff);
        } else {
            custom_lut_ = std::make_shared<const detail::HeavyKeeperDecayLut>(decay_parameter);
            lut_lo_ = custom_lut_->lo.data();
            lut_hi_ = custom_lut_->hi.data();
            zero_cutoff_ = custom_lut_->zero_cutoff;
        }

        if constexpr (K > 0) {
            min_heap_.reserve(K);
            heap_index_.assign(HEAP_TABLE_CAPACITY, IndexSlot{});
        }
    }

    void update(const KeyType& key, uint64_t count = 1) {
        if (count != 1ULL) [[unlikely]] {
            update_batch(key, count);
            return;
        }

        const uint64_t key_hash = detail::hash_item(key);

        uint64_t heap_min = 0;
        if constexpr (K > 0) {
            const HeapIdxT heap_idx = lookup_heap_idx(key, key_hash);
            if (heap_idx != INVALID_IDX) {
                const uint64_t new_count = sat_add_u64(min_heap_[heap_idx].count, 1ULL);
                min_heap_[heap_idx].count = new_count;
                const std::size_t heap_size = min_heap_.size();
                const std::size_t left = 2 * static_cast<std::size_t>(heap_idx) + 1;
                if (left < heap_size) {
                    const std::size_t right = left + 1;
                    if (min_heap_[left].count < new_count ||
                        (right < heap_size && min_heap_[right].count < new_count)) [[unlikely]] {
                        sift_down(heap_idx);
                    }
                }
                return;
            }
            if (min_heap_.size() < K) [[unlikely]] {
                heap_insert_direct(key, key_hash, 1ULL);
                return;
            }
            heap_min = min_heap_[0].count;
        }

        const std::size_t group_idx = compute_group_index(key_hash);
        const uint16_t fp = compute_fingerprint(key_hash);
        const SlotUpdateResult res = update_group_unit(table_[group_idx], fp);

        if constexpr (K > 0) {
            if (res.estimate > heap_min) [[unlikely]] {
                heap_promote_and_evict(key, key_hash, res.estimate, group_idx, res.slot);
            }
        }
    }

    [[nodiscard]] uint64_t estimate(const KeyType& key) const noexcept {
        const uint64_t key_hash = detail::hash_item(key);

        if constexpr (K > 0) {
            const HeapIdxT heap_idx = lookup_heap_idx(key, key_hash);
            if (heap_idx != INVALID_IDX) {
                return min_heap_[heap_idx].count;
            }
            if (min_heap_.size() < K) {
                return 0ULL;
            }
        }

        const std::size_t group_idx = compute_group_index(key_hash);
        const uint16_t fp = compute_fingerprint(key_hash);
        const BucketGroup& group = table_[group_idx];

#if defined(__SSE4_1__) && !defined(ALGOAT_HEAVY_KEEPER_SCALAR_ONLY)
        if constexpr (Depth == 4) {
            const __m128i v_all = load_group_128(group);
            const __m128i v_cnt = _mm_srli_si128(v_all, 8);
            const __m128i eq_fp = _mm_cmpeq_epi16(v_all, _mm_set1_epi16(static_cast<short>(fp)));
            const __m128i eq_zero = _mm_cmpeq_epi16(v_cnt, _mm_setzero_si128());
            const __m128i match = _mm_andnot_si128(eq_zero, eq_fp);
            const uint32_t mask = static_cast<uint32_t>(_mm_movemask_epi8(match)) & kSimdLow4Mask;
            if (mask == 0U) {
                return 0ULL;
            }
            const unsigned slot = static_cast<unsigned>(std::countr_zero(mask)) >> 1;
            return static_cast<uint64_t>(group.count[slot]);
        }
#endif

        for (std::size_t slot = 0; slot < Depth; ++slot) {
            const uint16_t cur_count = group.count[slot];
            if (cur_count > 0 && group.fp[slot] == fp) {
                return static_cast<uint64_t>(cur_count);
            }
        }
        return 0ULL;
    }

    [[nodiscard]] std::vector<HeavyHitter> top_k() const {
        std::vector<HeavyHitter> result;
        if constexpr (K == 0) {
            return result;
        }
        result.reserve(min_heap_.size());
        for (const auto& entry : min_heap_) {
            result.push_back(HeavyHitter{
                .key = entry.key,
                .estimated_frequency = entry.count,
            });
        }
        std::sort(result.begin(), result.end(), [](const HeavyHitter& lhs, const HeavyHitter& rhs) {
            if (lhs.estimated_frequency != rhs.estimated_frequency) {
                return lhs.estimated_frequency > rhs.estimated_frequency;
            }
            if constexpr (std::totally_ordered<KeyType>) {
                return lhs.key < rhs.key;
            } else {
                return false;
            }
        });
        return result;
    }

    void clear() noexcept {
        std::fill(table_.begin(), table_.end(), BucketGroup{});
        if constexpr (K > 0) {
            min_heap_.clear();
            std::fill(heap_index_.begin(), heap_index_.end(), IndexSlot{});
        }
        rng_state_ = initial_seed_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        std::size_t bytes = table_.capacity() * sizeof(BucketGroup);
        if constexpr (K > 0) {
            bytes += min_heap_.capacity() * sizeof(HeapEntry);
            bytes += heap_index_.capacity() * sizeof(IndexSlot);
        }
        if (custom_lut_) {
            bytes += custom_lut_->memory_bytes();
        }
        return bytes;
    }

    [[nodiscard]] constexpr std::size_t capacity_k() const noexcept {
        return K;
    }

    [[nodiscard]] constexpr std::size_t depth() const noexcept {
        return Depth;
    }

    [[nodiscard]] constexpr std::size_t width() const noexcept {
        return Width;
    }

    [[nodiscard]] double decay_parameter() const noexcept {
        return decay_parameter_;
    }

private:
    using HeapIdxT = std::conditional_t<
        (K < std::numeric_limits<uint8_t>::max()), uint8_t,
        std::conditional_t<(K < std::numeric_limits<uint16_t>::max()), uint16_t, uint32_t>>;
    static constexpr HeapIdxT INVALID_IDX = std::numeric_limits<HeapIdxT>::max();
    static constexpr std::size_t HEAP_TABLE_CAPACITY =
        (K > 0) ? std::bit_ceil(std::max<std::size_t>(16, 4 * K)) : 0;
    static constexpr std::size_t HEAP_TABLE_MASK =
        (HEAP_TABLE_CAPACITY > 0) ? (HEAP_TABLE_CAPACITY - 1) : 0;
    static constexpr uint32_t kSimdLow4Mask = 0xFFU;
    static constexpr uint64_t kSmallBatchThreshold = 16ULL;

    struct alignas((Depth == 4) ? 16 : ((Depth == 8) ? 32 : 4)) BucketGroup {
        std::array<uint16_t, Depth> fp{};
        std::array<uint16_t, Depth> count{};
    };
    static_assert(sizeof(BucketGroup) == Depth * 4,
                  "HeavyKeeper::BucketGroup must be exactly Depth * 4 bytes");

    struct HeapEntry {
        KeyType key{};
        uint64_t count{0};
    };

    struct IndexSlot {
        HeapIdxT heap_idx{INVALID_IDX};
        uint8_t tag{0};
    };

    struct GroupScanResult {
        std::size_t match_slot{Depth};
        std::size_t empty_slot{Depth};
        std::size_t min_slot{0};
        uint16_t min_count{std::numeric_limits<uint16_t>::max()};
    };

    struct SlotUpdateResult {
        uint64_t estimate{0};
        std::size_t slot{Depth};
    };

    [[nodiscard]] static constexpr uint64_t sat_add_u64(uint64_t lhs, uint64_t rhs) noexcept {
        if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
            return std::numeric_limits<uint64_t>::max();
        }
        return lhs + rhs;
    }

    [[nodiscard]] static constexpr uint16_t sat_u16(uint64_t value) noexcept {
        constexpr uint64_t kMax = std::numeric_limits<uint16_t>::max();
        return value >= kMax ? static_cast<uint16_t>(kMax) : static_cast<uint16_t>(value);
    }

    [[nodiscard]] static uint16_t compute_fingerprint(uint64_t key_hash) noexcept {
        return static_cast<uint16_t>(key_hash >> 48);
    }

    [[nodiscard]] static std::size_t compute_group_index(uint64_t key_hash) noexcept {
        if constexpr (std::has_single_bit(Width) && Width <= (1ULL << 32)) {
            return static_cast<std::size_t>((key_hash >> 16) & (Width - 1));
        } else {
            const uint64_t mixed = detail::wymum_mix128(key_hash, 0x9e3779b97f4a7c15ULL);
            return static_cast<std::size_t>(
                detail::hk_mulhi_u64(mixed, static_cast<uint64_t>(Width)));
        }
    }

#if defined(__SSE4_1__) && !defined(ALGOAT_HEAVY_KEEPER_SCALAR_ONLY)
    [[nodiscard]] static __m128i load_group_128(const BucketGroup& group) noexcept {
        static_assert(sizeof(BucketGroup) == sizeof(__m128i));
        __m128i vec{};
        std::memcpy(&vec, &group, sizeof(vec));
        return vec;
    }
#endif

    [[nodiscard]] static GroupScanResult scan_group_scalar(const BucketGroup& group,
                                                           uint16_t fp) noexcept {
        GroupScanResult scan;
        for (std::size_t slot = 0; slot < Depth; ++slot) {
            const uint16_t cur_count = group.count[slot];
            if (cur_count == 0) {
                if (scan.empty_slot == Depth) {
                    scan.empty_slot = slot;
                }
            } else if (group.fp[slot] == fp) {
                scan.match_slot = slot;
                return scan;
            } else if (cur_count < scan.min_count) {
                scan.min_count = cur_count;
                scan.min_slot = slot;
            }
        }
        return scan;
    }

    [[nodiscard]] uint64_t next_rand_u64() noexcept {
        rng_state_ += 0xa0761d6478bd642fULL;
        return detail::wymum_mix128(rng_state_, rng_state_ ^ 0xe7037ed1a0b428dbULL);
    }

    [[nodiscard]] uint32_t decay_threshold_unchecked(uint16_t cur_count) const noexcept {
        if (cur_count < detail::HeavyKeeperDecayLut::kLoSize) [[likely]] {
            return lut_lo_[cur_count];
        }
        return static_cast<uint32_t>((static_cast<uint64_t>(lut_hi_[cur_count >> 10]) *
                                      lut_lo_[cur_count & detail::HeavyKeeperDecayLut::kLoMask]) >>
                                     32);
    }

    [[nodiscard]] SlotUpdateResult update_group_unit(BucketGroup& group, uint16_t fp) noexcept {
#if defined(__SSE4_1__) && !defined(ALGOAT_HEAVY_KEEPER_SCALAR_ONLY)
        if constexpr (Depth == 4) {
            const __m128i v_all = load_group_128(group);
            const __m128i v_cnt = _mm_srli_si128(v_all, 8);
            const __m128i zero = _mm_setzero_si128();
            const __m128i eq_fp = _mm_cmpeq_epi16(v_all, _mm_set1_epi16(static_cast<short>(fp)));
            const __m128i eq_zero = _mm_cmpeq_epi16(v_cnt, zero);
            const __m128i match = _mm_andnot_si128(eq_zero, eq_fp);

            const uint32_t match_mask =
                static_cast<uint32_t>(_mm_movemask_epi8(match)) & kSimdLow4Mask;
            if (match_mask != 0U) {
                const std::size_t slot = static_cast<unsigned>(std::countr_zero(match_mask)) >> 1;
                const uint16_t cur_count = group.count[slot];
                const uint64_t updated = static_cast<uint64_t>(cur_count) + 1ULL;
                if (cur_count < std::numeric_limits<uint16_t>::max()) {
                    group.count[slot] = static_cast<uint16_t>(updated);
                }
                return {updated, slot};
            }

            const uint32_t empty_mask =
                static_cast<uint32_t>(_mm_movemask_epi8(eq_zero)) & kSimdLow4Mask;
            if (empty_mask != 0U) [[unlikely]] {
                const std::size_t slot = static_cast<unsigned>(std::countr_zero(empty_mask)) >> 1;
                group.fp[slot] = fp;
                group.count[slot] = 1;
                return {1ULL, slot};
            }

            const __m128i padded = _mm_unpackhi_epi64(v_all, _mm_set1_epi64x(-1LL));
            const uint32_t minpos_packed =
                static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_minpos_epu16(padded)));
            const uint16_t min_count = static_cast<uint16_t>(minpos_packed & 0xFFFFU);
            const std::size_t min_slot = (minpos_packed >> 16) & 0x3U;

            if (min_count < zero_cutoff_) {
                const uint32_t rand32 = static_cast<uint32_t>(next_rand_u64() >> 32);
                const uint32_t thresh = decay_threshold_unchecked(min_count);
                const uint16_t decrement = static_cast<uint16_t>(rand32 < thresh);
                const uint16_t next_count = static_cast<uint16_t>(min_count - decrement);
                const bool replaced = (next_count == 0);
                group.fp[min_slot] = replaced ? fp : group.fp[min_slot];
                group.count[min_slot] = replaced ? uint16_t{1} : next_count;
                return {replaced ? 1ULL : 0ULL, min_slot};
            }
            return {0ULL, Depth};
        }
#endif
        const GroupScanResult scan = scan_group_scalar(group, fp);
        if (scan.match_slot < Depth) {
            const uint16_t cur_count = group.count[scan.match_slot];
            const uint64_t updated = static_cast<uint64_t>(cur_count) + 1ULL;
            if (cur_count < std::numeric_limits<uint16_t>::max()) {
                group.count[scan.match_slot] = static_cast<uint16_t>(updated);
            }
            return {updated, scan.match_slot};
        }

        if (scan.empty_slot < Depth) {
            group.fp[scan.empty_slot] = fp;
            group.count[scan.empty_slot] = 1;
            return {1ULL, scan.empty_slot};
        }

        if (scan.min_count < zero_cutoff_) {
            const uint32_t rand32 = static_cast<uint32_t>(next_rand_u64() >> 32);
            const uint32_t thresh = decay_threshold_unchecked(scan.min_count);
            const uint16_t decrement = static_cast<uint16_t>(rand32 < thresh);
            const uint16_t next_count = static_cast<uint16_t>(scan.min_count - decrement);
            const bool replaced = (next_count == 0);
            group.fp[scan.min_slot] = replaced ? fp : group.fp[scan.min_slot];
            group.count[scan.min_slot] = replaced ? uint16_t{1} : next_count;
            return {replaced ? 1ULL : 0ULL, scan.min_slot};
        }
        return {0ULL, Depth};
    }

    ALGOAT_HK_NOINLINE void update_batch(const KeyType& key, uint64_t count) {
        if (count == 0ULL) {
            return;
        }
        const uint64_t key_hash = detail::hash_item(key);

        uint64_t heap_min = 0;
        if constexpr (K > 0) {
            const HeapIdxT heap_idx = lookup_heap_idx(key, key_hash);
            if (heap_idx != INVALID_IDX) {
                min_heap_[heap_idx].count = sat_add_u64(min_heap_[heap_idx].count, count);
                sift_down(heap_idx);
                return;
            }
            if (min_heap_.size() < K) {
                heap_insert_direct(key, key_hash, count);
                return;
            }
            heap_min = min_heap_[0].count;
        }

        const std::size_t group_idx = compute_group_index(key_hash);
        const uint16_t fp = compute_fingerprint(key_hash);
        const SlotUpdateResult res = update_group_batch(table_[group_idx], fp, count);

        if constexpr (K > 0) {
            if (res.estimate > heap_min) {
                heap_promote_and_evict(key, key_hash, res.estimate, group_idx, res.slot);
            }
        }
    }

    ALGOAT_HK_NOINLINE void heap_insert_direct(const KeyType& key, uint64_t key_hash,
                                               uint64_t count) {
        if constexpr (K > 0) {
            const HeapIdxT new_idx = static_cast<HeapIdxT>(min_heap_.size());
            min_heap_.push_back(HeapEntry{key, count});
            insert_heap_index(min_heap_[new_idx].key, key_hash, new_idx);
            sift_up(new_idx);
        }
    }

    ALGOAT_HK_NOINLINE void heap_promote_and_evict(const KeyType& key, uint64_t key_hash,
                                                   uint64_t est, std::size_t group_idx,
                                                   std::size_t promoted_slot) {
        if constexpr (K > 0) {
            // Copy incoming key before mutating state so throwing KeyType copies preserve
            // invariants
            KeyType incoming_key = key;
            delete_heap_index(min_heap_[0].key);
            KeyType evicted_key = std::move(min_heap_[0].key);
            const uint64_t evicted_count = min_heap_[0].count;

            min_heap_[0].key = std::move(incoming_key);
            min_heap_[0].count = est;
            insert_heap_index(min_heap_[0].key, key_hash, 0);
            sift_down(0);

            // Maintain heap/table disjointness: clear promoted slot, then write back evicted key
            if (promoted_slot < Depth) {
                table_[group_idx].fp[promoted_slot] = 0;
                table_[group_idx].count[promoted_slot] = 0;
            }
            write_back_evicted(evicted_key, evicted_count);
        }
    }

    [[nodiscard]] SlotUpdateResult update_group_batch(BucketGroup& group, uint16_t fp,
                                                      uint64_t count) noexcept {
        const GroupScanResult scan = scan_group_scalar(group, fp);
        if (scan.match_slot < Depth) {
            const uint16_t cur_count = group.count[scan.match_slot];
            const uint64_t updated = sat_add_u64(static_cast<uint64_t>(cur_count), count);
            if (cur_count < std::numeric_limits<uint16_t>::max()) {
                group.count[scan.match_slot] = sat_u16(updated);
            }
            return {updated, scan.match_slot};
        }

        if (scan.empty_slot < Depth) {
            group.fp[scan.empty_slot] = fp;
            group.count[scan.empty_slot] = sat_u16(count);
            return {count, scan.empty_slot};
        }

        const uint64_t claimed = decay_slot_batch(group, scan.min_slot, fp, count);
        return {claimed, scan.min_slot};
    }

    void write_back_evicted(const KeyType& evicted_key, uint64_t evicted_count) noexcept {
        const uint16_t clamped_count = sat_u16(evicted_count);
        if (clamped_count == 0) {
            return;
        }
        const uint64_t evicted_hash = detail::hash_item(evicted_key);
        const std::size_t group_idx = compute_group_index(evicted_hash);
        const uint16_t evicted_fp = compute_fingerprint(evicted_hash);
        BucketGroup& group = table_[group_idx];

        const GroupScanResult scan = scan_group_scalar(group, evicted_fp);
        if (scan.match_slot < Depth) {
            if (group.count[scan.match_slot] < clamped_count) {
                group.count[scan.match_slot] = clamped_count;
            }
            return;
        }

        if (scan.empty_slot < Depth) {
            group.fp[scan.empty_slot] = evicted_fp;
            group.count[scan.empty_slot] = clamped_count;
        } else if (scan.min_count < clamped_count) {
            group.fp[scan.min_slot] = evicted_fp;
            group.count[scan.min_slot] = clamped_count;
        }
    }

    [[nodiscard]] uint64_t decay_slot_batch(BucketGroup& group, std::size_t slot, uint16_t fp,
                                            uint64_t count) noexcept {
        uint16_t& slot_fp = group.fp[slot];
        uint16_t& slot_count = group.count[slot];
        if (slot_count >= zero_cutoff_) {
            return 0ULL;
        }
        if (count <= kSmallBatchThreshold) {
            for (uint64_t step = 0; step < count; ++step) {
                if (slot_count >= zero_cutoff_) {
                    return 0ULL;
                }
                if (static_cast<uint32_t>(next_rand_u64() >> 32) <
                    decay_threshold_unchecked(slot_count)) {
                    --slot_count;
                    if (slot_count == 0) {
                        slot_fp = fp;
                        const uint64_t claimed = count - step;
                        slot_count = sat_u16(claimed);
                        return claimed;
                    }
                }
            }
            return 0ULL;
        }

        constexpr double kInvTwoPow32 = 2.3283064365386962890625e-10;          // 2^-32
        constexpr double kInvTwoPow53 = 1.1102230246251565404236316680908e-16; // 2^-53
        constexpr double kTwoPow64 = 18446744073709551616.0;                   // exact 2^64

        uint64_t remaining = count;
        while (remaining > 0 && slot_count < zero_cutoff_) {
            const uint32_t thresh = decay_threshold_unchecked(slot_count);
            if (thresh == 0U) {
                break;
            }
            const double decay_prob = static_cast<double>(thresh) * kInvTwoPow32;
            const uint64_t r53 = (next_rand_u64() >> 11) + 1ULL;
            const double uniform = static_cast<double>(r53) * kInvTwoPow53;
            const double log_one_minus_p = std::log1p(-decay_prob);

            uint64_t skip_steps = 1ULL;
            if (log_one_minus_p < 0.0) {
                if (std::isfinite(log_one_minus_p)) {
                    const double skip_fp = std::floor(std::log(uniform) / log_one_minus_p) + 1.0;
                    if (!(skip_fp < kTwoPow64) || skip_fp > static_cast<double>(remaining)) {
                        break;
                    }
                    skip_steps = static_cast<uint64_t>(skip_fp);
                    if (skip_steps == 0ULL) {
                        skip_steps = 1ULL;
                    }
                }
            } else {
                break;
            }

            if (skip_steps > remaining) {
                break;
            }
            remaining -= skip_steps;
            --slot_count;
            if (slot_count == 0) {
                slot_fp = fp;
                const uint64_t claimed = sat_add_u64(remaining, 1ULL);
                slot_count = sat_u16(claimed);
                return claimed;
            }
        }
        return 0ULL;
    }

    [[nodiscard]] static uint8_t compute_tag(uint64_t key_hash) noexcept {
        return static_cast<uint8_t>(key_hash >> 56);
    }

    [[nodiscard]] std::size_t find_heap_slot(const KeyType& key, uint64_t key_hash) const noexcept {
        const uint8_t tag = compute_tag(key_hash);
        std::size_t slot = static_cast<std::size_t>(key_hash) & HEAP_TABLE_MASK;
        while (heap_index_[slot].heap_idx != INVALID_IDX) {
            if (heap_index_[slot].tag == tag && min_heap_[heap_index_[slot].heap_idx].key == key) {
                return slot;
            }
            slot = (slot + 1) & HEAP_TABLE_MASK;
        }
        return slot;
    }

    [[nodiscard]] HeapIdxT lookup_heap_idx(const KeyType& key, uint64_t key_hash) const noexcept {
        return heap_index_[find_heap_slot(key, key_hash)].heap_idx;
    }

    void insert_heap_index(const KeyType& key, uint64_t key_hash, HeapIdxT heap_idx) noexcept {
        const std::size_t slot = find_heap_slot(key, key_hash);
        heap_index_[slot].heap_idx = heap_idx;
        heap_index_[slot].tag = compute_tag(key_hash);
    }

    void delete_heap_index(const KeyType& key) noexcept {
        const uint64_t key_hash = detail::hash_item(key);
        const std::size_t slot = find_heap_slot(key, key_hash);
        if (heap_index_[slot].heap_idx == INVALID_IDX) {
            return;
        }

        std::size_t dst = slot;
        std::size_t probe = (dst + 1) & HEAP_TABLE_MASK;
        while (heap_index_[probe].heap_idx != INVALID_IDX) {
            const KeyType& probe_key = min_heap_[heap_index_[probe].heap_idx].key;
            const std::size_t home =
                static_cast<std::size_t>(detail::hash_item(probe_key)) & HEAP_TABLE_MASK;
            if (((probe - home) & HEAP_TABLE_MASK) >= ((probe - dst) & HEAP_TABLE_MASK)) {
                heap_index_[dst] = heap_index_[probe];
                dst = probe;
            }
            probe = (probe + 1) & HEAP_TABLE_MASK;
        }
        heap_index_[dst] = IndexSlot{};
    }

    void sift_up(HeapIdxT idx) noexcept {
        while (idx > 0) {
            const HeapIdxT parent = static_cast<HeapIdxT>((idx - 1) / 2);
            if (min_heap_[idx].count < min_heap_[parent].count) {
                const std::size_t slot_child =
                    find_heap_slot(min_heap_[idx].key, detail::hash_item(min_heap_[idx].key));
                const std::size_t slot_parent =
                    find_heap_slot(min_heap_[parent].key, detail::hash_item(min_heap_[parent].key));
                std::swap(min_heap_[idx], min_heap_[parent]);
                heap_index_[slot_child].heap_idx = parent;
                heap_index_[slot_parent].heap_idx = idx;
                idx = parent;
            } else {
                break;
            }
        }
    }

    ALGOAT_HK_NOINLINE void sift_down(HeapIdxT idx) noexcept {
        const std::size_t heap_size = min_heap_.size();
        while (true) {
            const std::size_t left = 2 * static_cast<std::size_t>(idx) + 1;
            if (left >= heap_size) [[likely]] {
                break;
            }
            std::size_t smallest = left;
            const std::size_t right = left + 1;
            if (right < heap_size && min_heap_[right].count < min_heap_[left].count) {
                smallest = right;
            }
            if (min_heap_[smallest].count < min_heap_[idx].count) {
                const HeapIdxT smallest_idx = static_cast<HeapIdxT>(smallest);
                const std::size_t slot_curr =
                    find_heap_slot(min_heap_[idx].key, detail::hash_item(min_heap_[idx].key));
                const std::size_t slot_smallest = find_heap_slot(
                    min_heap_[smallest_idx].key, detail::hash_item(min_heap_[smallest_idx].key));
                std::swap(min_heap_[idx], min_heap_[smallest_idx]);
                heap_index_[slot_curr].heap_idx = smallest_idx;
                heap_index_[slot_smallest].heap_idx = idx;
                idx = smallest_idx;
            } else {
                break;
            }
        }
    }

    double decay_parameter_{decay_base};
    uint64_t initial_seed_{default_seed};
    uint64_t rng_state_{default_seed};

    std::shared_ptr<const detail::HeavyKeeperDecayLut> custom_lut_{};
    const uint32_t* lut_lo_{nullptr};
    const uint32_t* lut_hi_{nullptr};
    uint32_t zero_cutoff_{0};

    std::vector<BucketGroup> table_;
    std::vector<HeapEntry> min_heap_;
    std::vector<IndexSlot> heap_index_;
};

} // namespace algoat::sketches

#undef ALGOAT_HK_NOINLINE

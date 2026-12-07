/**
 * @file parallel_scan.hpp
 * @brief Blelloch work-efficient parallel prefix scan and parallel stream compaction (filter).
 *
 * Implements a cache-tiled, work-stealing Blelloch parallel prefix scan (@c parallel_scan and
 * @c parallel_scan_copy) alongside a parallel stream compaction filter (@c parallel_filter).
 *
 * Key architectural properties:
 * - **Strict O(N) Work-Efficiency**: Total binary operations are bounded strictly by <= 2N across
 *   all input sizes and associative monoids (including non-commutative monoids such as matrix
 *   multiplication and string concatenation).
 * - **Dormant Work-Stealing Execution**: Dispatches cache-sized tiles onto Algoat's persistent
 *   @c ParallelWorkerPool backed by per-worker @c WorkStealingDeque instances (0% idle CPU usage,
 *   zero per-call thread creation, dynamic load balancing).
 * - **Hardware-Aware Cache Tiling**: Dynamically computes tile sizes from
 *   @c algoat::core::HardwareTopology L2 cache capacity and @c sizeof(T) to maximize L2 residency
 *   and keep DRAM traffic to 3N (read-only Pass 1 + read/write Pass 2).
 * - **SIMD Fast Paths**: Optional AVX2 and ARM NEON vectorized reduction and in-register prefix
 *   scan kernels for 32-bit and 64-bit integer addition.
 */

#pragma once

#include "algoat/core/hardware_topology.hpp"
#include "algoat/parallel/detail/parallel_pool.hpp"

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(ALGOAT_PARALLEL_SCAN_SCALAR_ONLY)
#if defined(__AVX2__)
#include <immintrin.h>
#define ALGOAT_PARALLEL_SCAN_HAS_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ALGOAT_PARALLEL_SCAN_HAS_NEON 1
#endif
#endif

namespace algoat::parallel {

/**
 * @enum ScanType
 * @brief Selects between inclusive and exclusive prefix scan semantics.
 */
enum class ScanType {
    Inclusive, ///< Output[i] = identity (+) Input[0] (+) ... (+) Input[i].
    Exclusive  ///< Output[i] = identity (+) Input[0] (+) ... (+) Input[i-1].
};

namespace detail {

/// @brief Minimum element count before engaging multi-threaded execution.
inline constexpr std::size_t kParallelScanThreshold = 32768U;

/// @brief Trait detecting standard addition functors eligible for SIMD integer fast paths.
template <typename T, typename BinaryOp>
inline constexpr bool kIsStdPlusForSimdInt =
    (std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t> ||
     std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t>) &&
    (std::is_same_v<std::remove_cvref_t<BinaryOp>, std::plus<>> ||
     std::is_same_v<std::remove_cvref_t<BinaryOp>, std::plus<T>>);

/**
 * @brief Computes cache-aware tile count for @p n elements of type @p T across @p num_workers.
 *
 * Sizes tiles to fit within half of L2 cache (clamped to [32 KiB, 256 KiB]) while ensuring
 * at least 4 tiles per worker for dynamic work-stealing granularity and keeping the Blelloch
 * summary tree small enough that total binary operations remain strictly <= 2N.
 */
template <typename T>
[[nodiscard]] inline std::size_t compute_tile_count(std::size_t n,
                                                    std::size_t num_workers) noexcept {
    if (n == 0U || num_workers <= 1U) {
        return 1U;
    }

    const std::size_t l2_bytes = core::HardwareTopology::instance().l2_cache_size();
    const std::size_t raw_budget = (l2_bytes > 0U) ? (l2_bytes / 2U) : std::size_t{131072U};
    const std::size_t target_bytes =
        std::clamp(raw_budget, std::size_t{32768U}, std::size_t{262144U});
    const std::size_t elem_size = std::max<std::size_t>(sizeof(T), 1U);
    const std::size_t tile_elems = std::max<std::size_t>(1024U, target_bytes / elem_size);

    const std::size_t cache_tiles = (n + tile_elems - 1U) / tile_elems;
    const std::size_t min_steal_tiles = num_workers * 4U;
    const std::size_t max_tiles_by_n = std::max<std::size_t>(2U, n / 1024U);
    const std::size_t max_tiles = std::min<std::size_t>(num_workers * 32U, max_tiles_by_n);

    const std::size_t desired = std::max(cache_tiles, min_steal_tiles);
    return std::clamp(desired, std::size_t{2U}, std::max<std::size_t>(2U, max_tiles));
}

/// @brief Computes half-open tile range [start, end) with uniform element distribution.
[[nodiscard]] inline std::pair<std::size_t, std::size_t>
tile_bounds(std::size_t tile_idx, std::size_t num_tiles, std::size_t n) noexcept {
    const std::size_t base = n / num_tiles;
    const std::size_t rem = n % num_tiles;
    const std::size_t start = tile_idx * base + std::min(tile_idx, rem);
    const std::size_t len = base + (tile_idx < rem ? 1U : 0U);
    return {start, start + len};
}

/**
 * @brief Executes the Blelloch Up-Sweep and Down-Sweep exclusive scan on a power-of-two array.
 *
 * Preserves left-to-right associativity for non-commutative monoids: during the Down-Sweep,
 * the right child receives @c op(ancestor_prefix, left_subtree_sum).
 */
template <typename T, typename BinaryOp>
inline void blelloch_tree_exclusive_scan(std::span<T> tree, BinaryOp& op, const T& identity) {
    const std::size_t n = tree.size();
    if (n <= 1U) {
        if (n == 1U) {
            tree[0] = identity;
        }
        return;
    }

    // Phase 1: Up-Sweep (Reduce) — builds partial subtree sums in-place.
    for (std::size_t stride = 1U; stride < n; stride <<= 1U) {
        const std::size_t step = stride << 1U;
        for (std::size_t i = 0U; i < n; i += step) {
            const std::size_t l = i + stride - 1U;
            const std::size_t r = i + step - 1U;
            tree[r] = op(tree[l], tree[r]);
        }
    }

    // Set root to identity element before Down-Sweep.
    tree[n - 1U] = identity;

    // Phase 2: Down-Sweep — propagates exclusive prefixes down to leaves.
    // Operand order op(tree[r], t) keeps earlier tiles on the left for non-commutative ops.
    for (std::size_t stride = n >> 1U; stride >= 1U; stride >>= 1U) {
        const std::size_t step = stride << 1U;
        for (std::size_t i = 0U; i < n; i += step) {
            const std::size_t l = i + stride - 1U;
            const std::size_t r = i + step - 1U;
            T t = std::move(tree[l]);
            tree[l] = tree[r];
            tree[r] = op(tree[r], t);
        }
    }
}

#if defined(ALGOAT_PARALLEL_SCAN_HAS_AVX2)
template <typename T>
    requires(std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>)
[[nodiscard]] inline T simd_reduce_tile_32(const T* data, std::size_t len) noexcept {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::size_t i = 0U;
    for (; i + 16U <= len; i += 16U) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8U));
        acc0 = _mm256_add_epi32(acc0, v0);
        acc1 = _mm256_add_epi32(acc1, v1);
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    if (i + 8U <= len) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        acc0 = _mm256_add_epi32(acc0, v);
        i += 8U;
    }
    alignas(32) std::uint32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc0);
    std::uint32_t sum = 0U;
    for (std::size_t k = 0U; k < 8U; ++k) {
        sum += lanes[k];
    }
    for (; i < len; ++i) {
        sum += static_cast<std::uint32_t>(data[i]);
    }
    return static_cast<T>(sum);
}

template <typename T>
    requires(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t>)
[[nodiscard]] inline T simd_reduce_tile_64(const T* data, std::size_t len) noexcept {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 4U));
        acc0 = _mm256_add_epi64(acc0, v0);
        acc1 = _mm256_add_epi64(acc1, v1);
    }
    acc0 = _mm256_add_epi64(acc0, acc1);
    if (i + 4U <= len) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        acc0 = _mm256_add_epi64(acc0, v);
        i += 4U;
    }
    alignas(32) std::uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc0);
    std::uint64_t sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < len; ++i) {
        sum += static_cast<std::uint64_t>(data[i]);
    }
    return static_cast<T>(sum);
}

template <typename T>
    requires(std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>)
inline void simd_scan_tile_32(const T* src, T* dst, std::size_t len, T prefix,
                              ScanType type) noexcept {
    std::uint32_t carry = static_cast<std::uint32_t>(prefix);
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m256i orig = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i v = _mm256_add_epi32(orig, _mm256_slli_si256(orig, 4));
        v = _mm256_add_epi32(v, _mm256_slli_si256(v, 8));

        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i lo_sum = _mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 3, 3, 3));
        const __m256i carry_hi = _mm256_set_m128i(lo_sum, _mm_setzero_si128());
        v = _mm256_add_epi32(v, carry_hi);

        const __m256i inc =
            _mm256_add_epi32(v, _mm256_set1_epi32(static_cast<std::int32_t>(carry)));
        if (type == ScanType::Inclusive) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), inc);
        } else {
            const __m256i exc = _mm256_sub_epi32(inc, orig);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), exc);
        }
        carry = static_cast<std::uint32_t>(_mm256_extract_epi32(inc, 7));
    }
    if (type == ScanType::Inclusive) {
        for (; i < len; ++i) {
            carry += static_cast<std::uint32_t>(src[i]);
            dst[i] = static_cast<T>(carry);
        }
    } else {
        for (; i < len; ++i) {
            const std::uint32_t val = static_cast<std::uint32_t>(src[i]);
            dst[i] = static_cast<T>(carry);
            carry += val;
        }
    }
}

template <typename T>
    requires(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t>)
inline void simd_scan_tile_64(const T* src, T* dst, std::size_t len, T prefix,
                              ScanType type) noexcept {
    std::uint64_t carry = static_cast<std::uint64_t>(prefix);
    std::size_t i = 0U;
    for (; i + 4U <= len; i += 4U) {
        const __m256i orig = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i v = _mm256_add_epi64(orig, _mm256_slli_si256(orig, 8));

        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i lo_sum = _mm_unpackhi_epi64(lo, lo);
        const __m256i carry_hi = _mm256_set_m128i(lo_sum, _mm_setzero_si128());
        v = _mm256_add_epi64(v, carry_hi);

        const __m256i inc =
            _mm256_add_epi64(v, _mm256_set1_epi64x(static_cast<std::int64_t>(carry)));
        if (type == ScanType::Inclusive) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), inc);
        } else {
            const __m256i exc = _mm256_sub_epi64(inc, orig);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), exc);
        }
        alignas(32) std::uint64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), inc);
        carry = lanes[3];
    }
    if (type == ScanType::Inclusive) {
        for (; i < len; ++i) {
            carry += static_cast<std::uint64_t>(src[i]);
            dst[i] = static_cast<T>(carry);
        }
    } else {
        for (; i < len; ++i) {
            const std::uint64_t val = static_cast<std::uint64_t>(src[i]);
            dst[i] = static_cast<T>(carry);
            carry += val;
        }
    }
}
#elif defined(ALGOAT_PARALLEL_SCAN_HAS_NEON)
template <typename T>
    requires(std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>)
[[nodiscard]] inline T simd_reduce_tile_32(const T* data, std::size_t len) noexcept {
    uint32x4_t acc = vdupq_n_u32(0U);
    std::size_t i = 0U;
    for (; i + 4U <= len; i += 4U) {
        std::uint32_t tmp[4];
        std::memcpy(tmp, data + i, sizeof(tmp));
        acc = vaddq_u32(acc, vld1q_u32(tmp));
    }
    std::uint32_t lanes[4];
    vst1q_u32(lanes, acc);
    std::uint32_t sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < len; ++i) {
        sum += static_cast<std::uint32_t>(data[i]);
    }
    return static_cast<T>(sum);
}

template <typename T>
    requires(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t>)
[[nodiscard]] inline T simd_reduce_tile_64(const T* data, std::size_t len) noexcept {
    uint64x2_t acc = vdupq_n_u64(0U);
    std::size_t i = 0U;
    for (; i + 2U <= len; i += 2U) {
        std::uint64_t tmp[2];
        std::memcpy(tmp, data + i, sizeof(tmp));
        acc = vaddq_u64(acc, vld1q_u64(tmp));
    }
    std::uint64_t lanes[2];
    vst1q_u64(lanes, acc);
    std::uint64_t sum = lanes[0] + lanes[1];
    for (; i < len; ++i) {
        sum += static_cast<std::uint64_t>(data[i]);
    }
    return static_cast<T>(sum);
}

template <typename T>
    requires(std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>)
inline void simd_scan_tile_32(const T* src, T* dst, std::size_t len, T prefix,
                              ScanType type) noexcept {
    std::uint32_t carry = static_cast<std::uint32_t>(prefix);
    const uint32x4_t zero = vdupq_n_u32(0U);
    std::size_t i = 0U;
    for (; i + 4U <= len; i += 4U) {
        std::uint32_t tmp[4];
        std::memcpy(tmp, src + i, sizeof(tmp));
        const uint32x4_t orig = vld1q_u32(tmp);
        uint32x4_t v = vaddq_u32(orig, vextq_u32(zero, orig, 3));
        v = vaddq_u32(v, vextq_u32(zero, v, 2));
        const uint32x4_t inc = vaddq_u32(v, vdupq_n_u32(carry));
        std::uint32_t out_lanes[4];
        if (type == ScanType::Inclusive) {
            vst1q_u32(out_lanes, inc);
        } else {
            vst1q_u32(out_lanes, vsubq_u32(inc, orig));
        }
        std::memcpy(dst + i, out_lanes, sizeof(out_lanes));
        carry = vgetq_lane_u32(inc, 3);
    }
    if (type == ScanType::Inclusive) {
        for (; i < len; ++i) {
            carry += static_cast<std::uint32_t>(src[i]);
            dst[i] = static_cast<T>(carry);
        }
    } else {
        for (; i < len; ++i) {
            const std::uint32_t val = static_cast<std::uint32_t>(src[i]);
            dst[i] = static_cast<T>(carry);
            carry += val;
        }
    }
}

template <typename T>
    requires(std::is_same_v<T, std::int64_t> || std::is_same_v<T, std::uint64_t>)
inline void simd_scan_tile_64(const T* src, T* dst, std::size_t len, T prefix,
                              ScanType type) noexcept {
    std::uint64_t carry = static_cast<std::uint64_t>(prefix);
    const uint64x2_t zero = vdupq_n_u64(0U);
    std::size_t i = 0U;
    for (; i + 2U <= len; i += 2U) {
        std::uint64_t tmp[2];
        std::memcpy(tmp, src + i, sizeof(tmp));
        const uint64x2_t orig = vld1q_u64(tmp);
        const uint64x2_t v = vaddq_u64(orig, vextq_u64(zero, orig, 1));
        const uint64x2_t inc = vaddq_u64(v, vdupq_n_u64(carry));
        std::uint64_t out_lanes[2];
        if (type == ScanType::Inclusive) {
            vst1q_u64(out_lanes, inc);
        } else {
            vst1q_u64(out_lanes, vsubq_u64(inc, orig));
        }
        std::memcpy(dst + i, out_lanes, sizeof(out_lanes));
        carry = vgetq_lane_u64(inc, 1);
    }
    if (type == ScanType::Inclusive) {
        for (; i < len; ++i) {
            carry += static_cast<std::uint64_t>(src[i]);
            dst[i] = static_cast<T>(carry);
        }
    } else {
        for (; i < len; ++i) {
            const std::uint64_t val = static_cast<std::uint64_t>(src[i]);
            dst[i] = static_cast<T>(carry);
            carry += val;
        }
    }
}
#endif

/// @brief Reduces a non-empty contiguous tile [data, data + len) using SIMD if eligible.
template <typename T, typename BinaryOp>
[[nodiscard]] inline T reduce_tile_contiguous(const T* data, std::size_t len, BinaryOp& op) {
#if defined(ALGOAT_PARALLEL_SCAN_HAS_AVX2) || defined(ALGOAT_PARALLEL_SCAN_HAS_NEON)
    if constexpr (kIsStdPlusForSimdInt<T, BinaryOp>) {
        if constexpr (sizeof(T) == 4U) {
            return simd_reduce_tile_32(data, len);
        } else {
            return simd_reduce_tile_64(data, len);
        }
    }
#endif
    T acc = data[0];
    for (std::size_t i = 1U; i < len; ++i) {
        acc = op(std::move(acc), data[i]);
    }
    return acc;
}

/// @brief Scans a contiguous tile [src, src + len) into [dst, dst + len) (aliasing allowed).
template <typename T, typename BinaryOp>
inline void scan_tile_contiguous(const T* src, T* dst, std::size_t len, const T& prefix,
                                 BinaryOp& op, ScanType type) {
    if (len == 0U) {
        return;
    }
#if defined(ALGOAT_PARALLEL_SCAN_HAS_AVX2) || defined(ALGOAT_PARALLEL_SCAN_HAS_NEON)
    if constexpr (kIsStdPlusForSimdInt<T, BinaryOp>) {
        if constexpr (sizeof(T) == 4U) {
            simd_scan_tile_32(src, dst, len, prefix, type);
            return;
        } else {
            simd_scan_tile_64(src, dst, len, prefix, type);
            return;
        }
    }
#endif
    T acc = prefix;
    if (type == ScanType::Inclusive) {
        for (std::size_t i = 0U; i < len; ++i) {
            acc = op(std::move(acc), src[i]);
            dst[i] = acc;
        }
    } else {
        for (std::size_t i = 0U; i + 1U < len; ++i) {
            T val = src[i];
            dst[i] = acc;
            acc = op(std::move(acc), std::move(val));
        }
        dst[len - 1U] = std::move(acc);
    }
}

/// @brief Reduces a non-empty random-access tile [first, first + len).
template <std::random_access_iterator InIt, typename T, typename BinaryOp>
[[nodiscard]] inline T reduce_tile_ra(InIt first, std::size_t len, BinaryOp& op) {
    if constexpr (std::contiguous_iterator<InIt> && std::is_same_v<std::iter_value_t<InIt>, T>) {
        return reduce_tile_contiguous(std::to_address(first), len, op);
    }
    T acc = static_cast<T>(first[0]);
    for (std::size_t i = 1U; i < len; ++i) {
        acc = op(std::move(acc), first[static_cast<std::iter_difference_t<InIt>>(i)]);
    }
    return acc;
}

/// @brief Scans a random-access tile [src, src + len) into [dst, dst + len).
template <std::random_access_iterator InIt, std::random_access_iterator OutIt, typename T,
          typename BinaryOp>
inline void scan_tile_ra(InIt src, OutIt dst, std::size_t len, const T& prefix, BinaryOp& op,
                         ScanType type) {
    if (len == 0U) {
        return;
    }
    if constexpr (std::contiguous_iterator<InIt> && std::contiguous_iterator<OutIt> &&
                  std::is_same_v<std::iter_value_t<InIt>, T> &&
                  std::is_same_v<std::iter_value_t<OutIt>, T>) {
        scan_tile_contiguous(std::to_address(src), std::to_address(dst), len, prefix, op, type);
        return;
    }
    T acc = prefix;
    if (type == ScanType::Inclusive) {
        for (std::size_t i = 0U; i < len; ++i) {
            acc = op(std::move(acc), src[static_cast<std::iter_difference_t<InIt>>(i)]);
            dst[static_cast<std::iter_difference_t<OutIt>>(i)] = acc;
        }
    } else {
        for (std::size_t i = 0U; i + 1U < len; ++i) {
            T val = static_cast<T>(src[static_cast<std::iter_difference_t<InIt>>(i)]);
            dst[static_cast<std::iter_difference_t<OutIt>>(i)] = acc;
            acc = op(std::move(acc), std::move(val));
        }
        dst[static_cast<std::iter_difference_t<OutIt>>(len - 1U)] = std::move(acc);
    }
}

} // namespace detail

/**
 * @brief Performs a work-efficient parallel prefix scan in-place over @c [first, last).
 *
 * Uses a single-pass sequential/SIMD scan below @c kParallelScanThreshold elements and a 3-stage
 * cache-tiled Blelloch algorithm with dynamic work-stealing above it. Preserves strict
 * left-to-right associativity for non-commutative monoids and guarantees <= 2N binary operations.
 *
 * @tparam It Contiguous iterator type.
 * @tparam Sent Sentinel type for @p It.
 * @tparam BinaryOp Associative binary operation (defaults to @c std::plus<>).
 * @tparam T Value / accumulator type (defaults to @c std::iter_value_t<It>).
 * @param first Iterator to the beginning of the range.
 * @param last Sentinel marking the end of the range.
 * @param op Associative binary operator.
 * @param identity Identity element (or initial prefix) for @p op.
 * @param type @c ScanType::Inclusive or @c ScanType::Exclusive.
 */
template <std::contiguous_iterator It, std::sentinel_for<It> Sent, typename BinaryOp = std::plus<>,
          typename T = std::iter_value_t<It>>
void parallel_scan(It first, Sent last, BinaryOp op = BinaryOp{},
                   std::type_identity_t<T> identity = T{},
                   ScanType type = ScanType::Inclusive) {
    const auto dist = std::ranges::distance(first, last);
    if (dist <= 0) {
        return;
    }
    const std::size_t n = static_cast<std::size_t>(dist);
    T* data = std::to_address(first);

    auto& pool = detail::ParallelWorkerPool::instance();
    if (n < detail::kParallelScanThreshold || pool.num_workers() <= 1U) {
        detail::scan_tile_contiguous(data, data, n, identity, op, type);
        return;
    }

    const std::size_t num_tiles = detail::compute_tile_count<T>(n, pool.num_workers());
    const std::size_t tree_size = std::bit_ceil(num_tiles);
    std::vector<T> tree(tree_size, identity);

    // Stage 1 (Pass 1 — Read-only): Reduce tiles [0, num_tiles - 1).
    // Skipping the last tile saves ~N/B operations and DRAM reads because the Blelloch
    // Down-Sweep overwrites the root with identity and never reads the last tile's total.
    pool.parallel_for_tiles(num_tiles - 1U, [&](std::size_t b) {
        const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
        tree[b] = detail::reduce_tile_contiguous(data + start, end - start, op);
    });

    // Stage 2: Exact Blelloch Up-Sweep & Down-Sweep on the compact tile-summary tree.
    detail::blelloch_tree_exclusive_scan(std::span<T>{tree}, op, identity);

    // Stage 3 (Pass 2 — Read/Write): Local prefix scan per tile seeded with exclusive prefix.
    pool.parallel_for_tiles(num_tiles, [&](std::size_t b) {
        const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
        detail::scan_tile_contiguous(data + start, data + start, end - start, tree[b], op, type);
    });
}

/**
 * @brief Range convenience overload for @c parallel_scan over any C++20 contiguous range.
 */
template <std::ranges::contiguous_range R, typename BinaryOp = std::plus<>,
          typename T = std::ranges::range_value_t<R>>
void parallel_scan(R&& range, BinaryOp op = BinaryOp{}, std::type_identity_t<T> identity = T{},
                   ScanType type = ScanType::Inclusive) {
    parallel_scan(std::ranges::begin(range), std::ranges::end(range), std::move(op),
                  std::move(identity), type);
}

/**
 * @brief Performs a work-efficient out-of-place parallel prefix scan from @c [first, last)
 * into @c d_first.
 *
 * Supports arbitrary random-access iterators (including @c std::deque) as well as contiguous
 * iterators. Handles @c d_first == first aliasing safely without extra copies.
 *
 * @return Output iterator one past the last written element.
 */
template <std::random_access_iterator InIt, std::random_access_iterator OutIt,
          typename BinaryOp = std::plus<>, typename T = std::iter_value_t<InIt>>
OutIt parallel_scan_copy(InIt first, InIt last, OutIt d_first, BinaryOp op = BinaryOp{},
                         std::type_identity_t<T> identity = T{},
                         ScanType type = ScanType::Inclusive) {
    const auto dist = std::distance(first, last);
    if (dist <= 0) {
        return d_first;
    }
    const std::size_t n = static_cast<std::size_t>(dist);

    if constexpr (std::contiguous_iterator<InIt> && std::contiguous_iterator<OutIt> &&
                  !std::is_const_v<std::remove_reference_t<std::iter_reference_t<InIt>>> &&
                  std::is_same_v<std::iter_value_t<InIt>, std::iter_value_t<OutIt>> &&
                  std::is_same_v<std::iter_value_t<InIt>, T>) {
        if (std::to_address(first) == std::to_address(d_first)) {
            parallel_scan(first, last, std::move(op), std::move(identity), type);
            return d_first + static_cast<std::iter_difference_t<OutIt>>(n);
        }
    }

    auto& pool = detail::ParallelWorkerPool::instance();
    if (n < detail::kParallelScanThreshold || pool.num_workers() <= 1U) {
        detail::scan_tile_ra<InIt, OutIt, T>(first, d_first, n, identity, op, type);
        return d_first + static_cast<std::iter_difference_t<OutIt>>(n);
    }

    const std::size_t num_tiles = detail::compute_tile_count<T>(n, pool.num_workers());
    const std::size_t tree_size = std::bit_ceil(num_tiles);
    std::vector<T> tree(tree_size, identity);

    // Stage 1: Parallel read-only tile reductions on tiles [0, num_tiles - 1).
    pool.parallel_for_tiles(num_tiles - 1U, [&](std::size_t b) {
        const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
        tree[b] = detail::reduce_tile_ra<InIt, T>(
            first + static_cast<std::iter_difference_t<InIt>>(start), end - start, op);
    });

    // Stage 2: Blelloch exclusive scan on tile summaries.
    detail::blelloch_tree_exclusive_scan(std::span<T>{tree}, op, identity);

    // Stage 3: Parallel tile local scans directly from input into output.
    pool.parallel_for_tiles(num_tiles, [&](std::size_t b) {
        const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
        detail::scan_tile_ra<InIt, OutIt, T>(
            first + static_cast<std::iter_difference_t<InIt>>(start),
            d_first + static_cast<std::iter_difference_t<OutIt>>(start), end - start, tree[b], op,
            type);
    });

    return d_first + static_cast<std::iter_difference_t<OutIt>>(n);
}

/**
 * @brief Performs parallel stream compaction (order-preserving @c std::copy_if) over @p input.
 *
 * Evaluates @p pred strictly once per element, computes exact output scatter offsets via a
 * Blelloch exclusive scan over per-tile match counts, and scatters matching elements in parallel.
 *
 * @tparam T Element type.
 * @tparam Predicate Unary predicate callable returning a boolean-testable value.
 * @param input Read-only contiguous span of input elements.
 * @param pred Predicate selecting elements to keep.
 * @return Compacted @c std::vector<T> preserving input order.
 */
template <typename T, typename Predicate>
[[nodiscard]] std::vector<T> parallel_filter(std::span<const T> input, Predicate&& pred) {
    const std::size_t n = input.size();
    if (n == 0U) {
        return {};
    }

    auto& pool = detail::ParallelWorkerPool::instance();
    if (n < detail::kParallelScanThreshold || pool.num_workers() <= 1U) {
        std::vector<T> out;
        for (std::size_t i = 0U; i < n; ++i) {
            if (pred(input[i])) {
                out.push_back(input[i]);
            }
        }
        return out;
    }

    const std::size_t num_tiles = detail::compute_tile_count<T>(n, pool.num_workers());
    const std::size_t tree_size = std::bit_ceil(num_tiles);
    auto flags = std::make_unique_for_overwrite<std::uint8_t[]>(n);
    std::vector<std::size_t> tile_counts(num_tiles, 0U);
    std::vector<std::size_t> tree(tree_size, 0U);

    // Stage 1: Evaluate predicate strictly once per element and tally per-tile matches.
    pool.parallel_for_tiles(num_tiles, [&](std::size_t b) {
        const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
        std::size_t count = 0U;
        for (std::size_t i = start; i < end; ++i) {
            const std::uint8_t keep = pred(input[i]) ? 1U : 0U;
            flags[i] = keep;
            count += keep;
        }
        tile_counts[b] = count;
        tree[b] = count;
    });

    // Stage 2: Blelloch exclusive scan over tile match counts to obtain exact scatter offsets.
    const std::size_t last_count = tile_counts[num_tiles - 1U];
    std::plus<std::size_t> add_op{};
    detail::blelloch_tree_exclusive_scan(std::span<std::size_t>{tree}, add_op, std::size_t{0U});
    const std::size_t total_matches = tree[num_tiles - 1U] + last_count;
    if (total_matches == 0U) {
        return {};
    }

    // Stage 3: Parallel order-preserving scatter into compacted output vector.
    if constexpr (std::is_default_constructible_v<T> && std::is_copy_assignable_v<T>) {
        std::vector<T> output(total_matches);
        pool.parallel_for_tiles(num_tiles, [&](std::size_t b) {
            if (tile_counts[b] == 0U) {
                return;
            }
            const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
            std::size_t dst = tree[b];
            for (std::size_t i = start; i < end; ++i) {
                if (flags[i] != 0U) {
                    output[dst++] = input[i];
                }
            }
        });
        return output;
    } else {
        std::vector<std::vector<T>> buckets(num_tiles);
        pool.parallel_for_tiles(num_tiles, [&](std::size_t b) {
            if (tile_counts[b] == 0U) {
                return;
            }
            const auto [start, end] = detail::tile_bounds(b, num_tiles, n);
            buckets[b].reserve(tile_counts[b]);
            for (std::size_t i = start; i < end; ++i) {
                if (flags[i] != 0U) {
                    buckets[b].push_back(input[i]);
                }
            }
        });
        std::vector<T> output;
        output.reserve(total_matches);
        for (auto& bucket : buckets) {
            for (auto& elem : bucket) {
                output.push_back(std::move(elem));
            }
        }
        return output;
    }
}

/**
 * @brief Range convenience overload for @c parallel_filter over any C++20 contiguous range.
 */
template <std::ranges::contiguous_range R, typename Predicate>
    requires(!std::is_same_v<std::remove_cvref_t<R>,
                             std::span<const std::ranges::range_value_t<R>>>)
[[nodiscard]] std::vector<std::ranges::range_value_t<R>> parallel_filter(const R& input,
                                                                         Predicate&& pred) {
    using ValueT = std::ranges::range_value_t<R>;
    return parallel_filter(std::span<const ValueT>{std::ranges::data(input),
                                                   std::ranges::size(input)},
                           std::forward<Predicate>(pred));
}

} // namespace algoat::parallel

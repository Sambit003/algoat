#pragma once

#include "algoat/meta/sorting_network.hpp"
#include "algoat/sketches/detail/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>

#if !defined(ALGOAT_COUNT_SKETCH_SCALAR_ONLY)
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

namespace algoat::sketches {

namespace detail {

[[nodiscard]] constexpr std::int32_t cs_clamp_i32(std::int64_t value) noexcept {
    constexpr std::int64_t kMin = std::numeric_limits<std::int32_t>::min();
    constexpr std::int64_t kMax = std::numeric_limits<std::int32_t>::max();
    return static_cast<std::int32_t>(std::clamp(value, kMin, kMax));
}

template <typename Vec> [[nodiscard]] inline Vec cs_load_vec(const std::int32_t* ptr) noexcept {
    Vec vec;
    std::memcpy(&vec, ptr, sizeof(Vec));
    return vec;
}

template <typename Vec> inline void cs_store_vec(std::int32_t* ptr, Vec vec) noexcept {
    std::memcpy(ptr, &vec, sizeof(Vec));
}

template <std::size_t N>
inline void cs_saturating_add_row(std::int32_t* dst, const std::int32_t* src) noexcept {
    std::size_t i = 0;

#if !defined(ALGOAT_COUNT_SKETCH_SCALAR_ONLY)
#if defined(__AVX512F__)
    if constexpr (N >= 16) {
        constexpr std::size_t kVecEnd = (N / 16U) * 16U;
        const __m512i int_max = _mm512_set1_epi32(std::numeric_limits<std::int32_t>::max());
        const __m512i zero = _mm512_setzero_si512();
        for (; i < kVecEnd; i += 16) {
            const __m512i a = cs_load_vec<__m512i>(dst + i);
            const __m512i b = cs_load_vec<__m512i>(src + i);
            const __m512i res = _mm512_add_epi32(a, b);
            const __m512i sat = _mm512_add_epi32(int_max, _mm512_srli_epi32(a, 31));
            // imm8 = 0x42 computes ~(a ^ b) & (a ^ res): bit 31 is 1 iff signed 32-bit overflow.
            const __m512i ovf = _mm512_ternarylogic_epi32(a, b, res, 0x42);
            const __mmask16 mask = _mm512_cmplt_epi32_mask(ovf, zero);
            const __m512i out = _mm512_mask_mov_epi32(res, mask, sat);
            cs_store_vec(dst + i, out);
        }
    }
#elif defined(__AVX2__)
    if constexpr (N >= 8) {
        constexpr std::size_t kVecEnd = (N / 8U) * 8U;
        const __m256i int_max256 = _mm256_set1_epi32(std::numeric_limits<std::int32_t>::max());
        for (; i < kVecEnd; i += 8) {
            const __m256i a = cs_load_vec<__m256i>(dst + i);
            const __m256i b = cs_load_vec<__m256i>(src + i);
            const __m256i res = _mm256_add_epi32(a, b);
            const __m256i sat = _mm256_add_epi32(int_max256, _mm256_srli_epi32(a, 31));
            const __m256i ovf =
                _mm256_andnot_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(a, res));
            const __m256i out = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(res), _mm256_castsi256_ps(sat), _mm256_castsi256_ps(ovf)));
            cs_store_vec(dst + i, out);
        }
    }
#elif defined(__SSE4_1__)
    if constexpr (N >= 4) {
        constexpr std::size_t kVecEnd = (N / 4U) * 4U;
        const __m128i int_max128 = _mm_set1_epi32(std::numeric_limits<std::int32_t>::max());
        for (; i < kVecEnd; i += 4) {
            const __m128i a = cs_load_vec<__m128i>(dst + i);
            const __m128i b = cs_load_vec<__m128i>(src + i);
            const __m128i res = _mm_add_epi32(a, b);
            const __m128i sat = _mm_add_epi32(int_max128, _mm_srli_epi32(a, 31));
            const __m128i ovf = _mm_andnot_si128(_mm_xor_si128(a, b), _mm_xor_si128(a, res));
            const __m128i out = _mm_castps_si128(
                _mm_blendv_ps(_mm_castsi128_ps(res), _mm_castsi128_ps(sat), _mm_castsi128_ps(ovf)));
            cs_store_vec(dst + i, out);
        }
    }
#elif defined(__SSE2__)
    if constexpr (N >= 4) {
        constexpr std::size_t kVecEnd = (N / 4U) * 4U;
        const __m128i int_max128 = _mm_set1_epi32(std::numeric_limits<std::int32_t>::max());
        for (; i < kVecEnd; i += 4) {
            const __m128i a = cs_load_vec<__m128i>(dst + i);
            const __m128i b = cs_load_vec<__m128i>(src + i);
            const __m128i res = _mm_add_epi32(a, b);
            const __m128i sat = _mm_add_epi32(int_max128, _mm_srli_epi32(a, 31));
            const __m128i ovf = _mm_andnot_si128(_mm_xor_si128(a, b), _mm_xor_si128(a, res));
            const __m128i mask = _mm_srai_epi32(ovf, 31);
            const __m128i out = _mm_or_si128(_mm_and_si128(sat, mask), _mm_andnot_si128(mask, res));
            cs_store_vec(dst + i, out);
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    if constexpr (N >= 4) {
        constexpr std::size_t kVecEnd = (N / 4U) * 4U;
        for (; i < kVecEnd; i += 4) {
            const int32x4_t a = vld1q_s32(dst + i);
            const int32x4_t b = vld1q_s32(src + i);
            vst1q_s32(dst + i, vqaddq_s32(a, b));
        }
    }
#endif
#endif

    for (; i < N; ++i) {
        dst[i] =
            cs_clamp_i32(static_cast<std::int64_t>(dst[i]) + static_cast<std::int64_t>(src[i]));
    }
}

template <std::size_t N>
[[nodiscard]] inline double cs_dot_product_i32(const std::int32_t* lhs,
                                               const std::int32_t* rhs) noexcept {
    double sum = 0.0;
    std::size_t i = 0;

#if !defined(ALGOAT_COUNT_SKETCH_SCALAR_ONLY)
#if defined(__AVX512F__)
    if constexpr (N >= 16) {
        constexpr std::size_t kVecEnd = (N / 16U) * 16U;
        __m512d acc512_0 = _mm512_setzero_pd();
        __m512d acc512_1 = _mm512_setzero_pd();
        for (; i < kVecEnd; i += 16) {
            const __m512d a0 = _mm512_cvtepi32_pd(cs_load_vec<__m256i>(lhs + i));
            const __m512d b0 = _mm512_cvtepi32_pd(cs_load_vec<__m256i>(rhs + i));
            const __m512d a1 = _mm512_cvtepi32_pd(cs_load_vec<__m256i>(lhs + i + 8));
            const __m512d b1 = _mm512_cvtepi32_pd(cs_load_vec<__m256i>(rhs + i + 8));
            acc512_0 = _mm512_fmadd_pd(a0, b0, acc512_0);
            acc512_1 = _mm512_fmadd_pd(a1, b1, acc512_1);
        }
        const __m512d acc512 = _mm512_add_pd(acc512_0, acc512_1);
        const __m256d acc512_hi =
            _mm256_add_pd(_mm512_castpd512_pd256(acc512), _mm512_extractf64x4_pd(acc512, 1));
        const __m128d acc512_128 =
            _mm_add_pd(_mm256_castpd256_pd128(acc512_hi), _mm256_extractf128_pd(acc512_hi, 1));
        sum += _mm_cvtsd_f64(_mm_add_sd(acc512_128, _mm_unpackhi_pd(acc512_128, acc512_128)));
    }
#elif defined(__AVX2__)
    if constexpr (N >= 8) {
        constexpr std::size_t kVecEnd = (N / 8U) * 8U;
        __m256d acc256_0 = _mm256_setzero_pd();
        __m256d acc256_1 = _mm256_setzero_pd();
        for (; i < kVecEnd; i += 8) {
            const __m256d a0 = _mm256_cvtepi32_pd(cs_load_vec<__m128i>(lhs + i));
            const __m256d b0 = _mm256_cvtepi32_pd(cs_load_vec<__m128i>(rhs + i));
            const __m256d a1 = _mm256_cvtepi32_pd(cs_load_vec<__m128i>(lhs + i + 4));
            const __m256d b1 = _mm256_cvtepi32_pd(cs_load_vec<__m128i>(rhs + i + 4));
#if defined(__FMA__)
            acc256_0 = _mm256_fmadd_pd(a0, b0, acc256_0);
            acc256_1 = _mm256_fmadd_pd(a1, b1, acc256_1);
#else
            acc256_0 = _mm256_add_pd(acc256_0, _mm256_mul_pd(a0, b0));
            acc256_1 = _mm256_add_pd(acc256_1, _mm256_mul_pd(a1, b1));
#endif
        }
        const __m256d acc256 = _mm256_add_pd(acc256_0, acc256_1);
        const __m128d acc256_128 =
            _mm_add_pd(_mm256_castpd256_pd128(acc256), _mm256_extractf128_pd(acc256, 1));
        sum += _mm_cvtsd_f64(_mm_add_sd(acc256_128, _mm_unpackhi_pd(acc256_128, acc256_128)));
    }
#elif defined(__SSE2__)
    if constexpr (N >= 4) {
        constexpr std::size_t kVecEnd = (N / 4U) * 4U;
        __m128d acc128_0 = _mm_setzero_pd();
        __m128d acc128_1 = _mm_setzero_pd();
        for (; i < kVecEnd; i += 4) {
            const __m128i va = cs_load_vec<__m128i>(lhs + i);
            const __m128i vb = cs_load_vec<__m128i>(rhs + i);
            const __m128d a0 = _mm_cvtepi32_pd(va);
            const __m128d b0 = _mm_cvtepi32_pd(vb);
            const __m128d a1 = _mm_cvtepi32_pd(_mm_srli_si128(va, 8));
            const __m128d b1 = _mm_cvtepi32_pd(_mm_srli_si128(vb, 8));
            acc128_0 = _mm_add_pd(acc128_0, _mm_mul_pd(a0, b0));
            acc128_1 = _mm_add_pd(acc128_1, _mm_mul_pd(a1, b1));
        }
        const __m128d acc128 = _mm_add_pd(acc128_0, acc128_1);
        sum += _mm_cvtsd_f64(_mm_add_sd(acc128, _mm_unpackhi_pd(acc128, acc128)));
    }
#elif defined(__aarch64__)
    if constexpr (N >= 4) {
        constexpr std::size_t kVecEnd = (N / 4U) * 4U;
        float64x2_t acc_lo = vdupq_n_f64(0.0);
        float64x2_t acc_hi = vdupq_n_f64(0.0);
        for (; i < kVecEnd; i += 4) {
            const int32x4_t va = vld1q_s32(lhs + i);
            const int32x4_t vb = vld1q_s32(rhs + i);
            const float64x2_t a0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(va)));
            const float64x2_t b0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vb)));
            const float64x2_t a1 = vcvtq_f64_s64(vmovl_high_s32(va));
            const float64x2_t b1 = vcvtq_f64_s64(vmovl_high_s32(vb));
            acc_lo = vfmaq_f64(acc_lo, a0, b0);
            acc_hi = vfmaq_f64(acc_hi, a1, b1);
        }
        sum += vaddvq_f64(vaddq_f64(acc_lo, acc_hi));
    }
#endif
#endif

    for (; i < N; ++i) {
        sum += static_cast<double>(lhs[i]) * static_cast<double>(rhs[i]);
    }
    return sum;
}

/// Overflow-free unbiased midpoint for sorted pairs (lo <= hi).
/// Uses round-half-to-even for integers so odd-sum pairs preserve E[median] == f(x).
template <typename T> [[nodiscard]] constexpr T cs_unbiased_midpoint(T lo, T hi) noexcept {
    if constexpr (std::is_integral_v<T>) {
        const T floor_mid = std::midpoint(lo, hi);
        const std::uint64_t sum_odd =
            (static_cast<std::uint64_t>(lo) ^ static_cast<std::uint64_t>(hi)) & 1ULL;
        const std::uint64_t mid_odd = static_cast<std::uint64_t>(floor_mid) & 1ULL;
        return floor_mid + static_cast<T>(sum_odd & mid_odd);
    } else {
        return std::midpoint(lo, hi);
    }
}

template <typename T, std::size_t Depth>
[[nodiscard]] constexpr T cs_median_of_rows(std::array<T, Depth>& values) noexcept {
    if constexpr (Depth == 1) {
        return values[0];
    } else if constexpr (Depth <= 16) {
        algoat::meta::sort_network(std::span<T, Depth>{values});
        if constexpr ((Depth & 1U) != 0U) {
            return values[Depth / 2];
        } else {
            return cs_unbiased_midpoint(values[Depth / 2 - 1], values[Depth / 2]);
        }
    } else {
        constexpr std::size_t kMid = Depth / 2;
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(kMid),
                         values.end());
        if constexpr ((Depth & 1U) != 0U) {
            return values[kMid];
        } else {
            const T lower = *std::max_element(values.begin(),
                                              values.begin() + static_cast<std::ptrdiff_t>(kMid));
            return cs_unbiased_midpoint(lower, values[kMid]);
        }
    }
}

} // namespace detail

/**
 * @brief Count-Sketch unbiased frequency, F2 moment, and inner-product estimator
 *        (Charikar, Chen, & Farach-Colton, ICALP 2002 / TCS 2004;
 *         Alon, Matias, & Szegedy, JCSS 1999).
 *
 * Uses per-row independent bucket hashes h_j(x) in [0, Width) paired with branchless
 * Rademacher sign hashes s_j(x) in {-1, +1} so that E[f_hat(x)] = f(x) with l2-norm
 * error guarantees (epsilon * ||A_{-x}||_2).
 *
 * @tparam KeyType Key domain type supported by detail::hash_item.
 * @tparam Depth   Number of independent hash rows (default 5; odd recommended).
 * @tparam Width   Number of signed 32-bit counters per row (default 2048).
 */
template <typename KeyType = std::uint64_t, std::size_t Depth = 5, std::size_t Width = 2048>
class CountSketch {
    static_assert(Depth > 0, "CountSketch requires Depth > 0");
    static_assert(Width > 0, "CountSketch requires Width > 0");
    static_assert(Width <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()),
                  "CountSketch requires Width <= UINT32_MAX");

public:
    using key_type = KeyType;
    static constexpr std::uint64_t kDefaultSeed = 0x9e3779b97f4a7c15ULL;

    /// Constructs a zero-initialized sketch with the default deterministic hash seed.
    CountSketch() noexcept : CountSketch(kDefaultSeed) {}

    /// Constructs a zero-initialized sketch with an explicit hash seed.
    explicit CountSketch(std::uint64_t seed) noexcept : seed_(seed) {
        std::uint64_t state = seed;
        for (std::size_t j = 0; j < Depth; ++j) {
            state += kDefaultSeed;
            row_seeds_[j] = detail::splitmix64(state);
        }
    }

    /// Increments (or decrements for negative weights) the frequency of key in the stream.
    void update(const KeyType& key, std::int64_t weight = 1) {
        if (weight == 0) [[unlikely]] {
            return;
        }
        // Any |weight| >= 2^32 saturates every int32_t counter regardless of current value;
        // symmetric clamping avoids -INT64_MIN UB and preserves opposite-sign full-span recovery.
        constexpr std::int64_t kSatSpan = std::int64_t{1} << 32;
        const std::int64_t clamped_weight = std::clamp(weight, -kSatSpan, kSatSpan);
        const std::uint64_t base_hash = detail::hash_item(key);

        for (std::size_t j = 0; j < Depth; ++j) {
            const std::uint64_t h = detail::splitmix64(base_hash ^ row_seeds_[j]);
            const std::size_t bucket = bucket_index(h);
            const std::int64_t delta = ((h >> 63) != 0ULL) ? clamped_weight : -clamped_weight;
            table_[j][bucket] =
                detail::cs_clamp_i32(static_cast<std::int64_t>(table_[j][bucket]) + delta);
        }
    }

    /// Returns the unbiased frequency estimate evaluated via median across rows.
    [[nodiscard]] std::int64_t estimate(const KeyType& key) const noexcept {
        const std::uint64_t base_hash = detail::hash_item(key);
        std::array<std::int64_t, Depth> row_estimates{};

        for (std::size_t j = 0; j < Depth; ++j) {
            const std::uint64_t h = detail::splitmix64(base_hash ^ row_seeds_[j]);
            const std::size_t bucket = bucket_index(h);
            const std::int64_t counter = static_cast<std::int64_t>(table_[j][bucket]);
            row_estimates[j] = ((h >> 63) != 0ULL) ? counter : -counter;
        }

        return detail::cs_median_of_rows(row_estimates);
    }

    /// Estimates the second frequency moment F2 = sum(f_i^2) via row-wise squared norms.
    [[nodiscard]] double estimate_f2() const noexcept {
        return inner_product(*this);
    }

    /// Estimates the inner product with another CountSketch sharing identical dimensions and seed.
    [[nodiscard]] double inner_product(const CountSketch& other) const noexcept {
        assert(seed_ == other.seed_ && "CountSketch::inner_product requires matching hash seeds");
        std::array<double, Depth> row_ip{};
        for (std::size_t j = 0; j < Depth; ++j) {
            row_ip[j] = detail::cs_dot_product_i32<Width>(table_[j].data(), other.table_[j].data());
        }
        return detail::cs_median_of_rows(row_ip);
    }

    /// Merges another sketch of identical dimensions and seed via SIMD saturating signed addition.
    void merge(const CountSketch& other) noexcept {
        assert(seed_ == other.seed_ && "CountSketch::merge requires matching hash seeds");
        for (std::size_t j = 0; j < Depth; ++j) {
            detail::cs_saturating_add_row<Width>(table_[j].data(), other.table_[j].data());
        }
    }

    /// Resets all sketch counters to zero while preserving the hash seed.
    void clear() noexcept {
        for (auto& row : table_) {
            row.fill(0);
        }
    }

    /// Number of independent hash rows.
    [[nodiscard]] static constexpr std::size_t depth() noexcept {
        return Depth;
    }

    /// Number of signed 32-bit buckets per row.
    [[nodiscard]] static constexpr std::size_t width() noexcept {
        return Width;
    }

    /// Counter table footprint in bytes (Depth * Width * sizeof(int32_t)).
    [[nodiscard]] static constexpr std::size_t memory_bytes() noexcept {
        return sizeof(table_);
    }

    /// Hash seed used to derive per-row bucket and sign hash functions.
    [[nodiscard]] constexpr std::uint64_t seed() const noexcept {
        return seed_;
    }

private:
    [[nodiscard]] static constexpr std::size_t bucket_index(std::uint64_t h) noexcept {
        if constexpr (std::has_single_bit(Width)) {
            return static_cast<std::size_t>(h & (Width - 1U));
        } else {
            // Lemire fast-range strictly over the low 32 bits so bit 63 (Rademacher sign)
            // remains completely disjoint and uncorrelated with bucket selection.
            return static_cast<std::size_t>(
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(h)) *
                 static_cast<std::uint64_t>(Width)) >>
                32);
        }
    }

    alignas(64) std::array<std::array<std::int32_t, Width>, Depth> table_{};
    std::array<std::uint64_t, Depth> row_seeds_{};
    std::uint64_t seed_{kDefaultSeed};
};

} // namespace algoat::sketches

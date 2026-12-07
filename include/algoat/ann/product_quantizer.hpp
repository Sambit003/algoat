/**
 * @file product_quantizer.hpp
 * @brief Product Quantization (PQ) and Asymmetric Distance Computation (ADC).
 *
 * Implements @c algoat::ann::ProductQuantizer (Jegou, Douze, & Schmid, IEEE TPAMI 2011;
 * Andre et al., ACM TOIS 2021) for 16x-32x float32 vector compression and L1-resident
 * approximate squared L2 distance evaluation.
 *
 * Key architectural properties:
 * - **Subspace-Parallel Training**: Reuses @c algoat::parallel::detail::ParallelWorkerPool
 *   to train all @c M orthogonal subspaces concurrently with Chase-Lev dynamic work-stealing,
 *   zero new OS thread spawning, and 0% idle CPU usage.
 * - **Cache-Conscious Layout**: Packs each subspace contiguously into a reusable worker-local
 *   buffer during k-means to eliminate strided cache-line evictions, and stores @c PrecomputedTable
 *   with power-of-two stride 256 so the 16 KiB LUT stays pinned in L1 data cache.
 * - **SIMD Acceleration**: AVX2 FMA and ARM NEON 4-centroid-wide L2 kernels for fast training
 *   and encoding, plus an optional AVX2 @c vpshufb Quick-ADC kernel for 4-bit (@c K <= 16) codes.
 */

#pragma once

#include "algoat/parallel/detail/parallel_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if !defined(ALGOAT_PRODUCT_QUANTIZER_SCALAR_ONLY)
#if defined(__AVX2__)
#include <immintrin.h>
#define ALGOAT_PQ_HAS_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ALGOAT_PQ_HAS_NEON 1
#endif
#endif

namespace algoat::ann {

/**
 * @struct PQConfig
 * @brief Hyperparameters governing Product Quantization codebook training and code width.
 */
struct PQConfig {
    std::size_t num_subvectors{8U};     ///< M: number of orthogonal subspaces (divides dim).
    std::size_t num_centroids{256U};    ///< K: centroids per subspace in [1, 256] (1 byte/code).
    std::size_t kmeans_iterations{25U}; ///< Maximum Lloyd's k-means iterations per subspace.
    std::uint64_t seed{42ULL};          ///< Deterministic PRNG seed for reproducible codebooks.
};

namespace detail {

inline constexpr std::size_t kPQTableStride = 256U;

/// @brief Deterministic SplitMix64 PRNG for reproducible cross-platform k-means seeding.
class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    [[nodiscard]] constexpr std::uint64_t next() noexcept {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    [[nodiscard]] constexpr std::size_t next_index(std::size_t bound) noexcept {
        return static_cast<std::size_t>(next() % static_cast<std::uint64_t>(bound));
    }

private:
    std::uint64_t state_;
};

/// @brief Computes exact squared L2 distance between two float subvectors of length @p d.
[[nodiscard]] inline float l2_sqr(const float* a, const float* b, std::size_t d) noexcept {
#if defined(ALGOAT_PQ_HAS_AVX2)
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0U;
    for (; i + 8U <= d; i += 8U) {
        const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(diff, diff, acc);
    }
    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    float total = _mm_cvtss_f32(sum4);
    for (; i < d; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }
    return total;
#elif defined(ALGOAT_PQ_HAS_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t i = 0U;
    for (; i + 4U <= d; i += 4U) {
        const float32x4_t diff = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc = vfmaq_f32(acc, diff, diff);
    }
    float total = vaddvq_f32(acc);
    for (; i < d; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }
    return total;
#else
    float total = 0.0f;
    for (std::size_t i = 0U; i < d; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }
    return total;
#endif
}

/// @brief Computes 0.5 * ||v||^2 for a float subvector of length @p d.
[[nodiscard]] inline float half_norm_sqr(const float* v, std::size_t d) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0U; i < d; ++i) {
        acc += v[i] * v[i];
    }
    return 0.5f * acc;
}

/**
 * @brief Finds the nearest centroid index in [0, k) using a transposed SoA centroid layout.
 *
 * Evaluates 8 centroids concurrently in AVX2 registers via @c _mm256_fnmadd_ps and branchless
 * @c _mm256_blendv_ps / @c _mm256_blendv_epi8 argmin with zero horizontal reductions.
 * Layout: @p centroids_t has shape @c [d, k_pad] where @p k_pad is rounded up to a multiple of 8,
 * and @p half_norms_pad has length @p k_pad with padding lanes set to @c +infinity.
 */
[[nodiscard]] inline std::uint8_t find_nearest_centroid_soa(const float* x,
                                                            const float* centroids_t,
                                                            const float* half_norms_pad,
                                                            std::size_t k, std::size_t k_pad,
                                                            std::size_t d) noexcept {
#if defined(ALGOAT_PQ_HAS_AVX2)
    (void)k;
    __m256 best_scores = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    __m256i best_ids = _mm256_setzero_si256();
    __m256i cur_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i step8 = _mm256_set1_epi32(8);

    for (std::size_t c = 0U; c < k_pad; c += 8U) {
        __m256 scores = _mm256_loadu_ps(half_norms_pad + c);
        for (std::size_t j = 0U; j < d; ++j) {
            const __m256 vx = _mm256_set1_ps(x[j]);
            const __m256 vc = _mm256_loadu_ps(centroids_t + j * k_pad + c);
            scores = _mm256_fnmadd_ps(vx, vc, scores);
        }
        const __m256 mask = _mm256_cmp_ps(scores, best_scores, _CMP_LT_OQ);
        best_scores = _mm256_blendv_ps(best_scores, scores, mask);
        best_ids = _mm256_blendv_epi8(best_ids, cur_ids, _mm256_castps_si256(mask));
        cur_ids = _mm256_add_epi32(cur_ids, step8);
    }

    alignas(32) float score_lanes[8];
    alignas(32) std::int32_t id_lanes[8];
    _mm256_store_ps(score_lanes, best_scores);
    _mm256_store_si256(reinterpret_cast<__m256i*>(id_lanes), best_ids);

    float best_score = score_lanes[0];
    std::int32_t best_id = id_lanes[0];
    for (std::size_t u = 1U; u < 8U; ++u) {
        if (score_lanes[u] < best_score ||
            (score_lanes[u] == best_score && id_lanes[u] < best_id)) {
            best_score = score_lanes[u];
            best_id = id_lanes[u];
        }
    }
    return static_cast<std::uint8_t>(best_id);
#elif defined(ALGOAT_PQ_HAS_NEON)
    (void)k;
    float32x4_t best_scores = vdupq_n_f32(std::numeric_limits<float>::infinity());
    uint32x4_t best_ids = vdupq_n_u32(0U);
    const std::uint32_t init_ids[4] = {0U, 1U, 2U, 3U};
    uint32x4_t cur_ids = vld1q_u32(init_ids);
    const uint32x4_t step4 = vdupq_n_u32(4U);

    for (std::size_t c = 0U; c < k_pad; c += 4U) {
        float32x4_t scores = vld1q_f32(half_norms_pad + c);
        for (std::size_t j = 0U; j < d; ++j) {
            const float32x4_t vx = vdupq_n_f32(x[j]);
            const float32x4_t vc = vld1q_f32(centroids_t + j * k_pad + c);
            scores = vfmsq_f32(scores, vx, vc);
        }
        const uint32x4_t mask = vcltq_f32(scores, best_scores);
        best_scores = vbslq_f32(mask, scores, best_scores);
        best_ids = vbslq_u32(mask, cur_ids, best_ids);
        cur_ids = vaddq_u32(cur_ids, step4);
    }

    float score_lanes[4];
    std::uint32_t id_lanes[4];
    vst1q_f32(score_lanes, best_scores);
    vst1q_u32(id_lanes, best_ids);

    float best_score = score_lanes[0];
    std::uint32_t best_id = id_lanes[0];
    for (std::size_t u = 1U; u < 4U; ++u) {
        if (score_lanes[u] < best_score ||
            (score_lanes[u] == best_score && id_lanes[u] < best_id)) {
            best_score = score_lanes[u];
            best_id = id_lanes[u];
        }
    }
    return static_cast<std::uint8_t>(best_id);
#else
    std::size_t best_idx = 0U;
    float best_score = std::numeric_limits<float>::infinity();
    for (std::size_t c = 0U; c < k; ++c) {
        float score = half_norms_pad[c];
        for (std::size_t j = 0U; j < d; ++j) {
            score -= x[j] * centroids_t[j * k_pad + c];
        }
        if (score < best_score) {
            best_score = score;
            best_idx = c;
        }
    }
    return static_cast<std::uint8_t>(best_idx);
#endif
}

/// @brief Transposes [k, d] centroids into SoA [d, k_pad] and fills half-norms with +inf padding.
inline void build_transposed_centroids(const float* centroids, std::size_t k, std::size_t k_pad,
                                       std::size_t d, float* centroids_t,
                                       float* half_norms_pad) noexcept {
    std::fill(centroids_t, centroids_t + d * k_pad, 0.0f);
    std::fill(half_norms_pad, half_norms_pad + k_pad, std::numeric_limits<float>::infinity());
    for (std::size_t c = 0U; c < k; ++c) {
        const float* src = centroids + c * d;
        half_norms_pad[c] = half_norm_sqr(src, d);
        for (std::size_t j = 0U; j < d; ++j) {
            centroids_t[j * k_pad + c] = src[j];
        }
    }
}

/// @brief Finds nearest centroid by exact L2 distance (used when half_norms are not precomputed).
[[nodiscard]] inline std::uint8_t find_nearest_centroid_l2(const float* x, const float* centroids,
                                                           std::size_t k, std::size_t d) noexcept {
    std::size_t best_idx = 0U;
    float best_dist = std::numeric_limits<float>::infinity();
    for (std::size_t c = 0U; c < k; ++c) {
        const float dist = l2_sqr(x, centroids + c * d, d);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = c;
        }
    }
    return static_cast<std::uint8_t>(best_idx);
}

} // namespace detail

/**
 * @class ProductQuantizer
 * @brief Product Quantization encoder/decoder and Asymmetric Distance Computation engine.
 */
class ProductQuantizer {
public:
    ProductQuantizer() = default;

    /**
     * @brief Constructs an untrained ProductQuantizer for @p dim -dimensional float32 vectors.
     * @throws std::invalid_argument If dimensions or PQConfig parameters are invalid.
     */
    explicit ProductQuantizer(std::size_t dim, PQConfig config = {}) : dim_(dim), config_(config) {
        if (dim_ == 0U) {
            throw std::invalid_argument("ProductQuantizer dimension must be > 0");
        }
        if (config_.num_subvectors == 0U || (dim_ % config_.num_subvectors) != 0U) {
            throw std::invalid_argument(
                "ProductQuantizer dimension must be divisible by num_subvectors (> 0)");
        }
        if (config_.num_centroids == 0U || config_.num_centroids > detail::kPQTableStride) {
            throw std::invalid_argument("ProductQuantizer num_centroids must be in [1, 256]");
        }
        if (config_.kmeans_iterations == 0U) {
            throw std::invalid_argument("ProductQuantizer kmeans_iterations must be > 0");
        }
        sub_dim_ = dim_ / config_.num_subvectors;
        k_pad_ = (config_.num_centroids + 7U) & ~std::size_t{7U};
        codebooks_.assign(config_.num_subvectors * config_.num_centroids * sub_dim_, 0.0f);
        codebooks_t_.assign(config_.num_subvectors * sub_dim_ * k_pad_, 0.0f);
        centroid_half_norms_.assign(config_.num_subvectors * k_pad_,
                                    std::numeric_limits<float>::infinity());
    }

    /**
     * @brief Trains all @c M subspace codebooks in parallel using Lloyd's k-means.
     *
     * Dispatches subspaces onto @c algoat::parallel::detail::ParallelWorkerPool, packs each
     * subspace contiguously to avoid strided cache-line evictions, splits empty clusters
     * deterministically, and stops early when centroids stabilize.
     *
     * @param training_vectors Flattened row-major array of @p num_vectors * @c dimension() floats.
     * @param num_vectors Number of training vectors (> 0).
     */
    void train(std::span<const float> training_vectors, std::size_t num_vectors) {
        if (dim_ == 0U) {
            throw std::logic_error("ProductQuantizer is default-constructed with dimension 0");
        }
        if (num_vectors == 0U) {
            throw std::invalid_argument("ProductQuantizer::train requires num_vectors > 0");
        }
        if (num_vectors > (std::numeric_limits<std::size_t>::max() / dim_) ||
            training_vectors.size() != num_vectors * dim_) {
            throw std::invalid_argument(
                "ProductQuantizer::train span size must equal num_vectors * dimension()");
        }

        const std::size_t m_count = config_.num_subvectors;
        const std::size_t k_count = config_.num_centroids;
        const std::size_t d = sub_dim_;
        const std::size_t max_iters = config_.kmeans_iterations;

        struct TrainSubspaceTask {
            ProductQuantizer* self;
            const float* training_vectors;
            std::size_t num_vectors;
            std::size_t k_count;
            std::size_t d;
            std::size_t max_iters;

            void operator()(std::size_t m) const {
                self->train_subspace(m, training_vectors, num_vectors, k_count, d, max_iters);
            }
        };

        auto& pool = parallel::detail::ParallelWorkerPool::instance();
        TrainSubspaceTask task{this, training_vectors.data(), num_vectors, k_count, d, max_iters};
        pool.parallel_for_tiles(m_count, task);
        trained_ = true;
    }

    /**
     * @brief Encodes a single @c dimension() -float vector into an @c M -byte compact code.
     */
    void encode(std::span<const float> vec, std::span<std::uint8_t> out_code) const {
        if (!trained_) {
            throw std::logic_error("ProductQuantizer must be trained before calling encode()");
        }
        if (vec.size() != dim_) {
            throw std::invalid_argument("ProductQuantizer::encode input size != dimension()");
        }
        if (out_code.size() != config_.num_subvectors) {
            throw std::invalid_argument("ProductQuantizer::encode output size != num_subvectors()");
        }
        encode_unchecked(vec.data(), out_code.data());
    }

    /**
     * @brief Encodes @p num_vectors row-major float vectors into @c num_vectors * M compact bytes.
     */
    void encode_batch(std::span<const float> vectors, std::size_t num_vectors,
                      std::span<std::uint8_t> out_codes) const {
        if (!trained_) {
            throw std::logic_error(
                "ProductQuantizer must be trained before calling encode_batch()");
        }
        if (num_vectors == 0U) {
            return;
        }
        if (num_vectors > (std::numeric_limits<std::size_t>::max() / dim_) ||
            vectors.size() != num_vectors * dim_) {
            throw std::invalid_argument(
                "ProductQuantizer::encode_batch vectors size != num_vectors * dimension()");
        }
        if (num_vectors > (std::numeric_limits<std::size_t>::max() / config_.num_subvectors) ||
            out_codes.size() != num_vectors * config_.num_subvectors) {
            throw std::invalid_argument(
                "ProductQuantizer::encode_batch out_codes size != num_vectors * num_subvectors()");
        }

        const std::size_t m_count = config_.num_subvectors;
        auto& pool = parallel::detail::ParallelWorkerPool::instance();
        constexpr std::size_t kTileVecs = 512U;
        if (num_vectors < kTileVecs * 2U || pool.num_workers() <= 1U) {
            for (std::size_t i = 0U; i < num_vectors; ++i) {
                encode_unchecked(vectors.data() + i * dim_, out_codes.data() + i * m_count);
            }
            return;
        }

        struct EncodeTileTask {
            const ProductQuantizer* self;
            const float* vectors;
            std::uint8_t* out_codes;
            std::size_t num_vectors;
            std::size_t dim;
            std::size_t m_count;
            std::size_t tile_vecs;

            void operator()(std::size_t tile) const {
                const std::size_t start = tile * tile_vecs;
                const std::size_t end = std::min(start + tile_vecs, num_vectors);
                for (std::size_t i = start; i < end; ++i) {
                    self->encode_unchecked(vectors + i * dim, out_codes + i * m_count);
                }
            }
        };

        const std::size_t num_tiles = (num_vectors + kTileVecs - 1U) / kTileVecs;
        EncodeTileTask task{this, vectors.data(), out_codes.data(), num_vectors, dim_, m_count,
                            kTileVecs};
        pool.parallel_for_tiles(num_tiles, task);
    }

    /**
     * @brief Decodes an @c M -byte code back into a reconstructed @c dimension() -float vector.
     */
    void decode(std::span<const std::uint8_t> code, std::span<float> out_vec) const {
        if (!trained_) {
            throw std::logic_error("ProductQuantizer must be trained before calling decode()");
        }
        if (code.size() != config_.num_subvectors) {
            throw std::invalid_argument("ProductQuantizer::decode code size != num_subvectors()");
        }
        if (out_vec.size() != dim_) {
            throw std::invalid_argument("ProductQuantizer::decode output size != dimension()");
        }

        const std::size_t m_count = config_.num_subvectors;
        const std::size_t k_count = config_.num_centroids;
        const std::size_t d = sub_dim_;
        for (std::size_t m = 0U; m < m_count; ++m) {
            const std::size_t cid = static_cast<std::size_t>(code[m]);
            if (cid >= k_count) {
                throw std::out_of_range("ProductQuantizer::decode code index >= num_centroids()");
            }
            const float* src = codebooks_.data() + (m * k_count + cid) * d;
            std::memcpy(out_vec.data() + m * d, src, d * sizeof(float));
        }
    }

    /**
     * @class PrecomputedTable
     * @brief L1-cache-resident M x 256 Asymmetric Distance Computation (ADC) lookup table.
     */
    class PrecomputedTable {
    public:
        PrecomputedTable() = default;

        /**
         * @brief Computes approximate squared L2 distance to a quantized code in O(M) lookups.
         *
         * Unrolls 4 subvectors per iteration with independent accumulators to hide FP add
         * latency while streaming out of L1 data cache.
         */
        [[nodiscard]] float distance_to_code(std::span<const std::uint8_t> code) const noexcept {
            const float* tbl = table_.data();
            const std::uint8_t* c = code.data();
            const std::size_t m_count = m_;

            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            std::size_t m = 0U;
            for (; m + 4U <= m_count; m += 4U) {
                d0 += tbl[(m + 0U) * detail::kPQTableStride + c[m + 0U]];
                d1 += tbl[(m + 1U) * detail::kPQTableStride + c[m + 1U]];
                d2 += tbl[(m + 2U) * detail::kPQTableStride + c[m + 2U]];
                d3 += tbl[(m + 3U) * detail::kPQTableStride + c[m + 3U]];
            }
            float sum = (d0 + d1) + (d2 + d3);
            for (; m < m_count; ++m) {
                sum += tbl[m * detail::kPQTableStride + c[m]];
            }
            return sum;
        }

        /**
         * @brief Evaluates exact ADC squared L2 distances for a contiguous batch of PQ codes.
         */
        void distance_to_codes(std::span<const std::uint8_t> codes, std::size_t num_codes,
                               std::span<float> out_distances) const {
            if (num_codes == 0U) {
                return;
            }
            if (m_ == 0U || num_codes > (std::numeric_limits<std::size_t>::max() / m_) ||
                codes.size() != num_codes * m_) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_codes codes size != num_codes * M");
            }
            if (out_distances.size() != num_codes) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_codes out_distances size != num_codes");
            }

            const float* tbl = table_.data();
            const std::uint8_t* base = codes.data();
            float* out = out_distances.data();
            const std::size_t m_count = m_;

            std::size_t i = 0U;
            for (; i + 4U <= num_codes; i += 4U) {
                const std::uint8_t* c0 = base + (i + 0U) * m_count;
                const std::uint8_t* c1 = base + (i + 1U) * m_count;
                const std::uint8_t* c2 = base + (i + 2U) * m_count;
                const std::uint8_t* c3 = base + (i + 3U) * m_count;

                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
                for (std::size_t m = 0U; m < m_count; ++m) {
                    const float* row = tbl + m * detail::kPQTableStride;
                    s0 += row[c0[m]];
                    s1 += row[c1[m]];
                    s2 += row[c2[m]];
                    s3 += row[c3[m]];
                }
                out[i + 0U] = s0;
                out[i + 1U] = s1;
                out[i + 2U] = s2;
                out[i + 3U] = s3;
            }
            for (; i < num_codes; ++i) {
                out[i] = distance_to_code(std::span<const std::uint8_t>{base + i * m_count,
                                                                        m_count});
            }
        }

        /**
         * @brief Quick-ADC SIMD in-register @c vpshufb batch evaluator for 4-bit (@c K <= 16) PQ.
         *
         * Quantizes each subspace's 16-entry LUT into 8-bit integers so all 16 entries reside in
         * a single XMM/YMM register and evaluates 32 subvector lookups per AVX2 @c vpshufb.
         * Falls back seamlessly to exact @c distance_to_codes when @c K > 16 or AVX2 is absent.
         */
        void distance_to_codes_quick_adc(std::span<const std::uint8_t> codes, std::size_t num_codes,
                                         std::span<float> out_distances) const {
            if (num_codes == 0U) {
                return;
            }
            if (m_ == 0U || num_codes > (std::numeric_limits<std::size_t>::max() / m_) ||
                codes.size() != num_codes * m_) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_codes_quick_adc codes size != num_codes * M");
            }
            if (out_distances.size() != num_codes) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_codes_quick_adc out_distances size != "
                    "num_codes");
            }

#if defined(ALGOAT_PQ_HAS_AVX2)
            if (k_ <= 16U && num_codes >= 32U) {
                // Quantize each M x 16 float table into 16 uint8_t entries with global scale.
                float global_min = std::numeric_limits<float>::infinity();
                float global_max = 0.0f;
                for (std::size_t m = 0U; m < m_; ++m) {
                    const float* row = table_.data() + m * detail::kPQTableStride;
                    for (std::size_t c = 0U; c < k_; ++c) {
                        global_min = std::min(global_min, row[c]);
                        global_max = std::max(global_max, row[c]);
                    }
                }
                const float range = global_max - global_min;
                if (range <= 1e-12f) {
                    const float constant_dist = global_min * static_cast<float>(m_);
                    std::fill(out_distances.begin(), out_distances.end(), constant_dist);
                    return;
                }
                const float inv_scale = 255.0f / range;
                const float scale = range / 255.0f;
                const float base_offset = global_min * static_cast<float>(m_);

                std::vector<std::uint8_t> qlut(m_ * 16U, 0U);
                for (std::size_t m = 0U; m < m_; ++m) {
                    const float* row = table_.data() + m * detail::kPQTableStride;
                    for (std::size_t c = 0U; c < k_; ++c) {
                        const float q = std::clamp((row[c] - global_min) * inv_scale, 0.0f, 255.0f);
                        qlut[m * 16U + c] = static_cast<std::uint8_t>(std::lround(q));
                    }
                }

                const std::uint8_t* base = codes.data();
                float* out = out_distances.data();
                std::size_t i = 0U;
                alignas(32) std::uint8_t lane_codes[32];
                alignas(32) std::uint16_t acc_lo_buf[16];
                alignas(32) std::uint16_t acc_hi_buf[16];

                for (; i + 32U <= num_codes; i += 32U) {
                    __m256i acc_lo = _mm256_setzero_si256();
                    __m256i acc_hi = _mm256_setzero_si256();
                    const __m256i zero = _mm256_setzero_si256();

                    for (std::size_t m = 0U; m < m_; ++m) {
                        for (std::size_t u = 0U; u < 32U; ++u) {
                            lane_codes[u] = base[(i + u) * m_ + m] & 0x0FU;
                        }
                        const auto* lut_ptr =
                            reinterpret_cast<const __m128i*>(qlut.data() + m * 16U);
                        const __m128i lut128 = _mm_loadu_si128(lut_ptr);
                        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
                        const __m256i idx =
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(lane_codes));
                        const __m256i res = _mm256_shuffle_epi8(lut256, idx);

                        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(res, zero));
                        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(res, zero));
                    }

                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_lo_buf), acc_lo);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_hi_buf), acc_hi);
                    // Unpacklo/hi operates within each 128-bit lane:
                    // lane 0: bytes 0..7 in acc_lo[0..7], bytes 8..15 in acc_hi[0..7]
                    // lane 1: bytes 16..23 in acc_lo[8..15], bytes 24..31 in acc_hi[8..15]
                    for (std::size_t u = 0U; u < 8U; ++u) {
                        out[i + u] = base_offset + static_cast<float>(acc_lo_buf[u]) * scale;
                        out[i + 8U + u] = base_offset + static_cast<float>(acc_hi_buf[u]) * scale;
                        out[i + 16U + u] =
                            base_offset + static_cast<float>(acc_lo_buf[8U + u]) * scale;
                        out[i + 24U + u] =
                            base_offset + static_cast<float>(acc_hi_buf[8U + u]) * scale;
                    }
                }
                for (; i < num_codes; ++i) {
                    out[i] = distance_to_code(std::span<const std::uint8_t>{base + i * m_, m_});
                }
                return;
            }
#endif
            distance_to_codes(codes, num_codes, out_distances);
        }

        [[nodiscard]] std::size_t num_subvectors() const noexcept {
            return m_;
        }

    private:
        friend class ProductQuantizer;
        std::vector<float> table_; // M * 256 floats (L1-cache resident)
        std::size_t m_{0U};
        std::size_t k_{0U};
    };

    /**
     * @brief Precomputes the M x 256 Asymmetric Distance Computation table for @p query.
     */
    [[nodiscard]] PrecomputedTable precompute_adc_table(std::span<const float> query) const {
        if (!trained_) {
            throw std::logic_error(
                "ProductQuantizer must be trained before calling precompute_adc_table()");
        }
        if (query.size() != dim_) {
            throw std::invalid_argument(
                "ProductQuantizer::precompute_adc_table query size != dimension()");
        }

        PrecomputedTable result;
        result.m_ = config_.num_subvectors;
        result.k_ = config_.num_centroids;
        result.table_.assign(config_.num_subvectors * detail::kPQTableStride, 0.0f);

        const std::size_t m_count = config_.num_subvectors;
        const std::size_t k_count = config_.num_centroids;
        const std::size_t d = sub_dim_;

        for (std::size_t m = 0U; m < m_count; ++m) {
            const float* q_sub = query.data() + m * d;
            const float* cb_sub = codebooks_.data() + m * k_count * d;
            float* dst_row = result.table_.data() + m * detail::kPQTableStride;
            for (std::size_t k = 0U; k < k_count; ++k) {
                dst_row[k] = detail::l2_sqr(q_sub, cb_sub + k * d, d);
            }
        }
        return result;
    }

    [[nodiscard]] std::size_t dimension() const noexcept {
        return dim_;
    }

    [[nodiscard]] std::size_t num_subvectors() const noexcept {
        return config_.num_subvectors;
    }

    [[nodiscard]] std::size_t num_centroids() const noexcept {
        return config_.num_centroids;
    }

    [[nodiscard]] std::size_t code_size_bytes() const noexcept {
        return (dim_ == 0U) ? 0U : config_.num_subvectors;
    }

    [[nodiscard]] bool is_trained() const noexcept {
        return trained_;
    }

private:
    void encode_unchecked(const float* vec, std::uint8_t* out_code) const noexcept {
        const std::size_t m_count = config_.num_subvectors;
        const std::size_t k_count = config_.num_centroids;
        const std::size_t d = sub_dim_;
        for (std::size_t m = 0U; m < m_count; ++m) {
            const float* x_sub = vec + m * d;
            const float* cb_t = codebooks_t_.data() + m * d * k_pad_;
            const float* hn_sub = centroid_half_norms_.data() + m * k_pad_;
            out_code[m] =
                detail::find_nearest_centroid_soa(x_sub, cb_t, hn_sub, k_count, k_pad_, d);
        }
    }

    void train_subspace(std::size_t m, const float* training_vectors, std::size_t num_vectors,
                        std::size_t k_count, std::size_t d, std::size_t max_iters) {
        // 1. Pack subspace m into a contiguous [sample_n, d] buffer for sequential cache access.
        // Cap at 128 points/centroid (FAISS-style stratified subsample) for fast <2s convergence.
        const std::size_t max_sample = std::max<std::size_t>(k_count * 128U, 4096U);
        const std::size_t sample_n = std::min(num_vectors, max_sample);
        std::vector<float> sub_data(sample_n * d);
        const std::size_t offset = m * d;

        detail::SplitMix64 rng(config_.seed ^ (static_cast<std::uint64_t>(m + 1U) *
                                               0x9E3779B97F4A7C15ULL));
        if (sample_n == num_vectors) {
            for (std::size_t i = 0U; i < num_vectors; ++i) {
                std::memcpy(sub_data.data() + i * d, training_vectors + i * dim_ + offset,
                            d * sizeof(float));
            }
        } else {
            for (std::size_t i = 0U; i < sample_n; ++i) {
                const std::size_t start = (i * num_vectors) / sample_n;
                const std::size_t end = ((i + 1U) * num_vectors) / sample_n;
                const std::size_t span = (end > start) ? (end - start) : 1U;
                const std::size_t pick = start + ((span > 1U) ? rng.next_index(span) : 0U);
                std::memcpy(sub_data.data() + i * d, training_vectors + pick * dim_ + offset,
                            d * sizeof(float));
            }
        }

        float* centroids = codebooks_.data() + m * k_count * d;
        float* centroids_t = codebooks_t_.data() + m * d * k_pad_;
        float* half_norms = centroid_half_norms_.data() + m * k_pad_;

        // 2. Deterministic spread initialization across sample_n without duplicates.
        const std::size_t unique_k = std::min(sample_n, k_count);
        std::vector<std::size_t> chosen;
        chosen.reserve(unique_k);

        if (unique_k == sample_n) {
            for (std::size_t i = 0U; i < unique_k; ++i) {
                chosen.push_back(i);
            }
        } else {
            const std::size_t stride = sample_n / unique_k;
            for (std::size_t c = 0U; c < unique_k; ++c) {
                const std::size_t base = c * stride;
                const std::size_t jitter = (stride > 1U) ? rng.next_index(stride) : 0U;
                chosen.push_back(base + jitter);
            }
        }

        for (std::size_t c = 0U; c < k_count; ++c) {
            const std::size_t src_idx = chosen[c % unique_k];
            std::memcpy(centroids + c * d, sub_data.data() + src_idx * d, d * sizeof(float));
        }

        // Reusable per-subspace accumulators (zero allocations inside the Lloyd loop).
        std::vector<float> new_sums(k_count * d, 0.0f);
        std::vector<std::size_t> counts(k_count, 0U);

        constexpr float kConvergenceEps = 1e-6f;

        // 3. Lloyd's k-means iterations with SoA SIMD argmin & empty-cluster splitting.
        for (std::size_t iter = 0U; iter < max_iters; ++iter) {
            detail::build_transposed_centroids(centroids, k_count, k_pad_, d, centroids_t,
                                               half_norms);

            std::fill(new_sums.begin(), new_sums.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0U);

            for (std::size_t i = 0U; i < sample_n; ++i) {
                const float* x = sub_data.data() + i * d;
                const std::size_t cid = static_cast<std::size_t>(detail::find_nearest_centroid_soa(
                    x, centroids_t, half_norms, k_count, k_pad_, d));
                counts[cid] += 1U;
                float* sum_dst = new_sums.data() + cid * d;
                for (std::size_t j = 0U; j < d; ++j) {
                    sum_dst[j] += x[j];
                }
            }

            // Update non-empty centroids and track maximum squared shift.
            float max_shift = 0.0f;
            std::size_t empty_clusters = 0U;
            for (std::size_t c = 0U; c < k_count; ++c) {
                if (counts[c] == 0U) {
                    ++empty_clusters;
                    continue;
                }
                const float inv_cnt = 1.0f / static_cast<float>(counts[c]);
                float* dst = centroids + c * d;
                const float* src = new_sums.data() + c * d;
                float shift = 0.0f;
                for (std::size_t j = 0U; j < d; ++j) {
                    const float updated = src[j] * inv_cnt;
                    const float delta = updated - dst[j];
                    shift += delta * delta;
                    dst[j] = updated;
                }
                max_shift = std::max(max_shift, shift);
            }

            // Recover empty clusters by splitting the largest populated cluster (FAISS strategy).
            if (empty_clusters > 0U && sample_n >= k_count) {
                constexpr float kSplitEps = 1e-4f;
                for (std::size_t c = 0U; c < k_count; ++c) {
                    if (counts[c] != 0U) {
                        continue;
                    }
                    std::size_t largest = 0U;
                    for (std::size_t j = 1U; j < k_count; ++j) {
                        if (counts[j] > counts[largest]) {
                            largest = j;
                        }
                    }
                    if (counts[largest] <= 1U) {
                        break;
                    }
                    float* dst = centroids + c * d;
                    float* src = centroids + largest * d;
                    for (std::size_t j = 0U; j < d; ++j) {
                        const float perturb = ((j & 1U) == 0U) ? kSplitEps : -kSplitEps;
                        dst[j] = src[j] + perturb;
                        src[j] = src[j] - perturb;
                    }
                    counts[c] = counts[largest] / 2U;
                    counts[largest] -= counts[c];
                    max_shift = std::max(max_shift, kSplitEps);
                }
            }

            if (max_shift < kConvergenceEps) {
                break;
            }
        }

        // Refresh transposed SoA codebooks and half-norms for fast encode() / encode_batch().
        detail::build_transposed_centroids(centroids, k_count, k_pad_, d, centroids_t, half_norms);
    }

    std::size_t dim_{0U};
    std::size_t sub_dim_{0U};
    std::size_t k_pad_{0U};
    PQConfig config_{};
    bool trained_{false};

    // Centroid codebooks: M subvectors * K centroids * sub_dim_ floats.
    std::vector<float> codebooks_;
    // Transposed SoA codebooks: M * sub_dim_ * k_pad_ floats for 8-wide SIMD argmin.
    std::vector<float> codebooks_t_;
    // Precomputed 0.5 * ||c||^2 (padded with +inf to k_pad_) for fast SIMD encode().
    std::vector<float> centroid_half_norms_;
};

} // namespace algoat::ann

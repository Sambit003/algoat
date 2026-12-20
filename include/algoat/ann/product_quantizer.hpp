/**
 * @file product_quantizer.hpp
 * @brief Product Quantization (PQ) and Asymmetric Distance Computation (ADC).
 *
 * Implements @c algoat::ann::ProductQuantizer (Jegou, Douze, & Schmid, IEEE TPAMI 2011;
 * Andre et al., ACM TOIS 2021) for 16x-32x float32 vector compression (up to 64x with 4-bit
 * packed Quick-ADC) and L1-resident approximate squared L2 distance evaluation.
 *
 * Key architectural properties:
 * - **Subspace-Parallel Training**: Reuses @c algoat::parallel::detail::ParallelWorkerPool
 *   to train all @c M orthogonal subspaces concurrently with Chase-Lev dynamic work-stealing,
 *   zero new OS thread spawning, and 0% idle CPU usage, with configurable FAISS-style
 *   stratified subsampling (@c PQConfig::max_points_per_centroid).
 * - **Cache-Conscious Layout**: Packs each subspace contiguously into a reusable worker-local
 *   buffer during k-means to eliminate strided cache-line evictions, and stores @c PrecomputedTable
 *   with power-of-two stride 256 so the 16 KiB LUT stays pinned in L1 data cache.
 * - **SIMD Acceleration**: Direct SoA squared-L2 AVX2 (8-wide) and AArch64 NEON (4-wide)
 *   argmin kernels (immune to half-norm catastrophic cancellation), plus a 32-vector
 *   nibble-packed AVX2 @c vpshufb Quick-ADC kernel for 4-bit (@c K <= 16) codes.
 */

#pragma once

#include "algoat/parallel/detail/parallel_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if !defined(ALGOAT_PRODUCT_QUANTIZER_SCALAR_ONLY)
#if defined(__AVX2__)
#include <immintrin.h>
#define ALGOAT_PQ_HAS_AVX2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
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
    std::size_t max_points_per_centroid{
        128U}; ///< FAISS-style stratified subsample cap per centroid (0 = use all vectors).
};

namespace detail {

inline constexpr std::size_t kPQTableStride = 256U;
inline constexpr std::size_t kQuickAdcBlockSize = 32U;
inline constexpr std::size_t kQuickAdcMaxSubvectors = 257U; // 257 * 255 == 65535 <= UINT16_MAX

#if defined(ALGOAT_PQ_HAS_AVX2)
/// @brief Fused multiply-add helper that compiles cleanly under -mavx2 without -mfma.
[[nodiscard]] inline __m256 fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

/// @brief Converts 32 uint16_t accumulators (split across acc_lo/acc_hi) into 32 scaled floats.
inline void store_quick_adc_block_32(__m256i acc_lo, __m256i acc_hi, __m256 v_scale,
                                     __m256 v_offset, float* dst) noexcept {
    // unpacklo/unpackhi operate in-lane:
    //   acc_lo lane 0 -> [0..7],   acc_hi lane 0 -> [8..15]
    //   acc_lo lane 1 -> [16..23], acc_hi lane 1 -> [24..31]
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_lo)));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_hi)));
    const __m256 f2 =
        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_lo, 1)));
    const __m256 f3 =
        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_hi, 1)));

    _mm256_storeu_ps(dst + 0U, fmadd_ps(f0, v_scale, v_offset));
    _mm256_storeu_ps(dst + 8U, fmadd_ps(f1, v_scale, v_offset));
    _mm256_storeu_ps(dst + 16U, fmadd_ps(f2, v_scale, v_offset));
    _mm256_storeu_ps(dst + 24U, fmadd_ps(f3, v_scale, v_offset));
}
#endif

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
        acc = fmadd_ps(diff, diff, acc);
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

/**
 * @brief Finds the nearest centroid index in [0, k) via direct SoA squared L2 distance.
 *
 * Evaluates 8 centroids concurrently in AVX2 (or 4 in AArch64 NEON) registers using
 * @c diff = vx - vc; scores = fmadd(diff, diff, scores) with branchless lane masking and zero
 * horizontal reductions, avoiding catastrophic cancellation on uncentered/large-offset data.
 * Layout: @p centroids_t has shape @c [d, k_pad] where @p k_pad is rounded up to a multiple of 8.
 */
[[nodiscard]] inline std::uint8_t find_nearest_centroid_soa(const float* x,
                                                            const float* centroids_t, std::size_t k,
                                                            std::size_t k_pad,
                                                            std::size_t d) noexcept {
#if defined(ALGOAT_PQ_HAS_AVX2)
    __m256 best_scores = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    __m256i best_ids = _mm256_setzero_si256();
    __m256i cur_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i step8 = _mm256_set1_epi32(8);
    const __m256i k_vec = _mm256_set1_epi32(static_cast<std::int32_t>(k));

    for (std::size_t c = 0U; c < k_pad; c += 8U) {
        __m256 scores = _mm256_setzero_ps();
        for (std::size_t j = 0U; j < d; ++j) {
            const __m256 vx = _mm256_set1_ps(x[j]);
            const __m256 vc = _mm256_loadu_ps(centroids_t + j * k_pad + c);
            const __m256 diff = _mm256_sub_ps(vx, vc);
            scores = fmadd_ps(diff, diff, scores);
        }
        const __m256 valid = _mm256_castsi256_ps(_mm256_cmpgt_epi32(k_vec, cur_ids));
        const __m256 mask = _mm256_and_ps(_mm256_cmp_ps(scores, best_scores, _CMP_LT_OQ), valid);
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
    float32x4_t best_scores = vdupq_n_f32(std::numeric_limits<float>::infinity());
    uint32x4_t best_ids = vdupq_n_u32(0U);
    const std::uint32_t init_ids[4] = {0U, 1U, 2U, 3U};
    uint32x4_t cur_ids = vld1q_u32(init_ids);
    const uint32x4_t step4 = vdupq_n_u32(4U);
    const uint32x4_t k_vec = vdupq_n_u32(static_cast<std::uint32_t>(k));

    for (std::size_t c = 0U; c < k_pad; c += 4U) {
        float32x4_t scores = vdupq_n_f32(0.0f);
        for (std::size_t j = 0U; j < d; ++j) {
            const float32x4_t vx = vdupq_n_f32(x[j]);
            const float32x4_t vc = vld1q_f32(centroids_t + j * k_pad + c);
            const float32x4_t diff = vsubq_f32(vx, vc);
            scores = vfmaq_f32(scores, diff, diff);
        }
        const uint32x4_t valid = vcltq_u32(cur_ids, k_vec);
        const uint32x4_t mask = vandq_u32(vcltq_f32(scores, best_scores), valid);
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
        float score = 0.0f;
        for (std::size_t j = 0U; j < d; ++j) {
            const float diff = x[j] - centroids_t[j * k_pad + c];
            score += diff * diff;
        }
        if (score < best_score) {
            best_score = score;
            best_idx = c;
        }
    }
    return static_cast<std::uint8_t>(best_idx);
#endif
}

/// @brief Transposes [k, d] centroids into SoA [d, k_pad] layout.
inline void build_transposed_centroids(const float* centroids, std::size_t k, std::size_t k_pad,
                                       std::size_t d, float* centroids_t) noexcept {
    std::fill(centroids_t, centroids_t + d * k_pad, 0.0f);
    for (std::size_t c = 0U; c < k; ++c) {
        const float* src = centroids + c * d;
        for (std::size_t j = 0U; j < d; ++j) {
            centroids_t[j * k_pad + c] = src[j];
        }
    }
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
        if (dim_ > (std::numeric_limits<std::size_t>::max() / k_pad_)) {
            throw std::invalid_argument("ProductQuantizer codebook size overflows size_t");
        }
        codebooks_.assign(dim_ * config_.num_centroids, 0.0f);
        codebooks_t_.assign(dim_ * k_pad_, 0.0f);
    }

    /**
     * @brief Trains all @c M subspace codebooks in parallel using Lloyd's k-means.
     *
     * Dispatches subspaces onto @c algoat::parallel::detail::ParallelWorkerPool, packs each
     * subspace contiguously to avoid strided cache-line evictions, splits empty clusters
     * deterministically with scale-aware perturbations, and stops early when centroids stabilize.
     * When @c PQConfig::max_points_per_centroid is non-zero, each subspace draws a deterministic
     * stratified subsample of up to @c num_centroids * max_points_per_centroid vectors; set
     * @c max_points_per_centroid to @c 0 to train on all @p num_vectors vectors.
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

        trained_ = false;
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
        EncodeTileTask task{this, vectors.data(), out_codes.data(), num_vectors,
                            dim_, m_count,        kTileVecs};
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
     * @brief Returns the byte size required to store @p num_codes in 4-bit Quick-ADC block layout.
     *
     * Layout groups codes into blocks of 32 vectors and packs pairs of 4-bit subspaces
     * @c (2p, 2p+1) into 32 contiguous bytes so each AVX2 @c vpshufb evaluates 32 vectors in
     * a single vector load without scalar gathers.
     */
    [[nodiscard]] std::size_t packed_quick_adc_size_bytes(std::size_t num_codes) const noexcept {
        if (dim_ == 0U || num_codes == 0U) {
            return 0U;
        }
        const std::size_t num_blocks = ((num_codes - 1U) / detail::kQuickAdcBlockSize) + 1U;
        const std::size_t num_pairs = (config_.num_subvectors + 1U) / 2U;
        return num_blocks * num_pairs * detail::kQuickAdcBlockSize;
    }

    /**
     * @brief Packs row-major 4-bit (@c K <= 16) codes into 32-vector transposed Quick-ADC blocks.
     *
     * Each 32-vector block stores @c ceil(M / 2) slices of 32 bytes: byte @c u holds
     * @c code[u][2p] in bits [0..3] and @c code[u][2p + 1] in bits [4..7] (0 if @c 2p + 1 >= M).
     * Trailing padding lanes in the final partial block are zero-filled.
     */
    void pack_codes_quick_adc(std::span<const std::uint8_t> codes, std::size_t num_codes,
                              std::span<std::uint8_t> out_packed) const {
        if (dim_ == 0U) {
            throw std::logic_error(
                "ProductQuantizer is default-constructed; cannot call pack_codes_quick_adc()");
        }
        if (config_.num_centroids > 16U) {
            throw std::logic_error(
                "ProductQuantizer::pack_codes_quick_adc requires num_centroids <= 16 (4-bit PQ)");
        }
        if (num_codes == 0U) {
            return;
        }
        const std::size_t m_count = config_.num_subvectors;
        const std::size_t k_count = config_.num_centroids;
        if (num_codes > (std::numeric_limits<std::size_t>::max() / m_count) ||
            codes.size() != num_codes * m_count) {
            throw std::invalid_argument(
                "ProductQuantizer::pack_codes_quick_adc codes size != num_codes * M");
        }
        const std::size_t num_blocks = ((num_codes - 1U) / detail::kQuickAdcBlockSize) + 1U;
        const std::size_t num_pairs = (m_count + 1U) / 2U;
        if (num_blocks > (std::numeric_limits<std::size_t>::max() / detail::kQuickAdcBlockSize) ||
            (num_blocks * detail::kQuickAdcBlockSize) >
                (std::numeric_limits<std::size_t>::max() / num_pairs)) {
            throw std::invalid_argument(
                "ProductQuantizer::pack_codes_quick_adc packed buffer size overflows size_t");
        }
        const std::size_t expected_packed = num_blocks * num_pairs * detail::kQuickAdcBlockSize;
        if (out_packed.size() != expected_packed) {
            throw std::invalid_argument("ProductQuantizer::pack_codes_quick_adc out_packed size != "
                                        "packed_quick_adc_size_bytes(num_codes)");
        }

        std::fill(out_packed.begin(), out_packed.end(), std::uint8_t{0U});
        const std::uint8_t* src = codes.data();
        std::uint8_t* dst = out_packed.data();

        for (std::size_t b = 0U; b < num_blocks; ++b) {
            const std::size_t vec_base = b * detail::kQuickAdcBlockSize;
            const std::size_t count =
                std::min<std::size_t>(detail::kQuickAdcBlockSize, num_codes - vec_base);
            std::uint8_t* blk_dst = dst + b * num_pairs * detail::kQuickAdcBlockSize;

            for (std::size_t p = 0U; p < num_pairs; ++p) {
                const std::size_t m_even = p * 2U;
                const std::size_t m_odd = m_even + 1U;
                const bool has_odd = (m_odd < m_count);
                std::uint8_t* slice = blk_dst + p * detail::kQuickAdcBlockSize;

                for (std::size_t u = 0U; u < count; ++u) {
                    const std::uint8_t* row = src + (vec_base + u) * m_count;
                    const std::uint8_t c_even = row[m_even];
                    if (c_even >= k_count) {
                        throw std::out_of_range(
                            "ProductQuantizer::pack_codes_quick_adc code index >= num_centroids()");
                    }
                    std::uint8_t c_odd = 0U;
                    if (has_odd) {
                        c_odd = row[m_odd];
                        if (c_odd >= k_count) {
                            throw std::out_of_range(
                                "ProductQuantizer::pack_codes_quick_adc code index >= "
                                "num_centroids()");
                        }
                    }
                    slice[u] = static_cast<std::uint8_t>((c_even & 0x0FU) |
                                                         static_cast<std::uint8_t>(c_odd << 4U));
                }
            }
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
         *
         * @pre @c code.size() >= num_subvectors()
         */
        [[nodiscard]] float distance_to_code(std::span<const std::uint8_t> code) const noexcept {
            assert(code.size() >= m_);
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
                out[i] =
                    distance_to_code(std::span<const std::uint8_t>{base + i * m_count, m_count});
            }
        }

        /**
         * @brief High-throughput Quick-ADC AVX2 @c vpshufb evaluator for 32-vector packed 4-bit
         * codes.
         *
         * Evaluates 32 vectors across pairs of subspaces per vector load using the pre-quantized
         * 8-bit LUT cached in @c PrecomputedTable (zero heap allocations per call). Falls back
         * cleanly to exact nibble-unpacked ADC when AVX2 is absent, @c M > 257, or table entries
         * are non-finite.
         */
        void distance_to_packed_codes_quick_adc(std::span<const std::uint8_t> packed_codes,
                                                std::size_t num_codes,
                                                std::span<float> out_distances) const {
            if (m_ == 0U) {
                throw std::logic_error("PrecomputedTable is default-constructed");
            }
            if (k_ > 16U) {
                throw std::logic_error(
                    "PrecomputedTable::distance_to_packed_codes_quick_adc requires K <= 16");
            }
            if (num_codes == 0U) {
                return;
            }
            const std::size_t num_blocks = ((num_codes - 1U) / detail::kQuickAdcBlockSize) + 1U;
            const std::size_t num_pairs = (m_ + 1U) / 2U;
            if (num_blocks >
                    (std::numeric_limits<std::size_t>::max() / detail::kQuickAdcBlockSize) ||
                (num_blocks * detail::kQuickAdcBlockSize) >
                    (std::numeric_limits<std::size_t>::max() / num_pairs)) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_packed_codes_quick_adc packed size overflows");
            }
            const std::size_t expected_packed = num_blocks * num_pairs * detail::kQuickAdcBlockSize;
            if (packed_codes.size() != expected_packed) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_packed_codes_quick_adc packed_codes size "
                    "mismatch");
            }
            if (out_distances.size() != num_codes) {
                throw std::invalid_argument(
                    "PrecomputedTable::distance_to_packed_codes_quick_adc out_distances size != "
                    "num_codes");
            }

            if (qlut_valid_ && qlut_constant_) {
                std::fill(out_distances.begin(), out_distances.end(), qlut_offset_);
                return;
            }

#if defined(ALGOAT_PQ_HAS_AVX2)
            if (qlut_valid_ && m_ <= detail::kQuickAdcMaxSubvectors) {
                const std::uint8_t* blk_ptr = packed_codes.data();
                const std::uint8_t* qlut_ptr = qlut_.data();
                float* out = out_distances.data();

                const __m256i mask_0f = _mm256_set1_epi8(0x0F);
                const __m256i zero = _mm256_setzero_si256();
                const __m256 v_scale = _mm256_set1_ps(qlut_scale_);
                const __m256 v_offset = _mm256_set1_ps(qlut_offset_);
                const std::size_t even_pairs = m_ / 2U;
                const bool has_odd = (m_ & 1U) != 0U;

                alignas(32) float tail_buf[detail::kQuickAdcBlockSize];
                for (std::size_t b = 0U; b < num_blocks; ++b) {
                    __m256i acc_lo = _mm256_setzero_si256();
                    __m256i acc_hi = _mm256_setzero_si256();

                    for (std::size_t p = 0U; p < even_pairs; ++p) {
                        const __m256i packed =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_ptr));
                        blk_ptr += detail::kQuickAdcBlockSize;

                        const __m256i lo_idx = _mm256_and_si256(packed, mask_0f);
                        const __m256i hi_idx =
                            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_0f);

                        const __m256i lut_even = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(qlut_ptr + (p * 2U) * 16U)));
                        const __m256i lut_odd = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(qlut_ptr + (p * 2U + 1U) * 16U)));

                        const __m256i r0 = _mm256_shuffle_epi8(lut_even, lo_idx);
                        const __m256i r1 = _mm256_shuffle_epi8(lut_odd, hi_idx);

                        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(r0, zero));
                        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(r0, zero));
                        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(r1, zero));
                        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(r1, zero));
                    }
                    if (has_odd) {
                        const __m256i packed =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_ptr));
                        blk_ptr += detail::kQuickAdcBlockSize;
                        const __m256i lo_idx = _mm256_and_si256(packed, mask_0f);
                        const __m256i lut_last = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(qlut_ptr + (m_ - 1U) * 16U)));
                        const __m256i r0 = _mm256_shuffle_epi8(lut_last, lo_idx);
                        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(r0, zero));
                        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(r0, zero));
                    }

                    const std::size_t vec_base = b * detail::kQuickAdcBlockSize;
                    const std::size_t count =
                        std::min<std::size_t>(detail::kQuickAdcBlockSize, num_codes - vec_base);
                    if (count == detail::kQuickAdcBlockSize) {
                        detail::store_quick_adc_block_32(acc_lo, acc_hi, v_scale, v_offset,
                                                         out + vec_base);
                    } else {
                        detail::store_quick_adc_block_32(acc_lo, acc_hi, v_scale, v_offset,
                                                         tail_buf);
                        std::memcpy(out + vec_base, tail_buf, count * sizeof(float));
                    }
                }
                return;
            }
#endif
            // Portable exact nibble-unpacked fallback (non-AVX2, M > 257, or non-finite LUT).
            const float* tbl = table_.data();
            const std::uint8_t* src = packed_codes.data();
            float* out = out_distances.data();
            for (std::size_t b = 0U; b < num_blocks; ++b) {
                const std::size_t vec_base = b * detail::kQuickAdcBlockSize;
                const std::size_t count =
                    std::min<std::size_t>(detail::kQuickAdcBlockSize, num_codes - vec_base);
                const std::uint8_t* blk_src = src + b * num_pairs * detail::kQuickAdcBlockSize;

                for (std::size_t u = 0U; u < count; ++u) {
                    float sum = 0.0f;
                    for (std::size_t p = 0U; p < num_pairs; ++p) {
                        const std::uint8_t packed_byte =
                            blk_src[p * detail::kQuickAdcBlockSize + u];
                        const std::size_t m_even = p * 2U;
                        const std::size_t m_odd = m_even + 1U;
                        sum += tbl[m_even * detail::kPQTableStride + (packed_byte & 0x0FU)];
                        if (m_odd < m_) {
                            sum += tbl[m_odd * detail::kPQTableStride + (packed_byte >> 4U)];
                        }
                    }
                    out[vec_base + u] = sum;
                }
            }
        }

        /**
         * @brief Quick-ADC SIMD in-register @c vpshufb batch evaluator for unpacked 4-bit codes.
         *
         * Uses the cached 8-bit quantized LUT from @c precompute_adc_table (zero per-call heap
         * allocations) and falls back cleanly to exact @c distance_to_codes when @c K > 16,
         * @c M > 257, LUT values are non-finite, or AVX2 is absent. For maximum SIMD throughput
         * without gather overhead, prefer @c ProductQuantizer::pack_codes_quick_adc with
         * @c distance_to_packed_codes_quick_adc.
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

            if (k_ <= 16U && qlut_valid_ && qlut_constant_) {
                std::fill(out_distances.begin(), out_distances.end(), qlut_offset_);
                return;
            }

#if defined(ALGOAT_PQ_HAS_AVX2)
            if (k_ <= 16U && qlut_valid_ && m_ <= detail::kQuickAdcMaxSubvectors &&
                num_codes >= detail::kQuickAdcBlockSize) {
                const std::uint8_t* base = codes.data();
                const std::uint8_t* qlut_ptr = qlut_.data();
                float* out = out_distances.data();
                const __m256i zero = _mm256_setzero_si256();
                const __m256 v_scale = _mm256_set1_ps(qlut_scale_);
                const __m256 v_offset = _mm256_set1_ps(qlut_offset_);

                std::size_t i = 0U;
                alignas(32) std::uint8_t lane_codes[detail::kQuickAdcBlockSize];

                for (; i + detail::kQuickAdcBlockSize <= num_codes;
                     i += detail::kQuickAdcBlockSize) {
                    __m256i acc_lo = _mm256_setzero_si256();
                    __m256i acc_hi = _mm256_setzero_si256();

                    for (std::size_t m = 0U; m < m_; ++m) {
                        for (std::size_t u = 0U; u < detail::kQuickAdcBlockSize; ++u) {
                            lane_codes[u] = base[(i + u) * m_ + m] & 0x0FU;
                        }
                        const auto* lut_ptr = reinterpret_cast<const __m128i*>(qlut_ptr + m * 16U);
                        const __m128i lut128 = _mm_loadu_si128(lut_ptr);
                        const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
                        const __m256i idx =
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(lane_codes));
                        const __m256i res = _mm256_shuffle_epi8(lut256, idx);

                        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(res, zero));
                        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(res, zero));
                    }

                    detail::store_quick_adc_block_32(acc_lo, acc_hi, v_scale, v_offset, out + i);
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
        std::vector<float> table_;       // M * 256 floats (L1-cache resident)
        std::vector<std::uint8_t> qlut_; // M * 16 quantized uint8_t entries for K <= 16 Quick-ADC
        float qlut_scale_{0.0f};
        float qlut_offset_{0.0f};
        bool qlut_valid_{false};
        bool qlut_constant_{false};
        std::size_t m_{0U};
        std::size_t k_{0U};
    };

    /**
     * @brief Precomputes the M x 256 Asymmetric Distance Computation table for @p query.
     *
     * When @c num_centroids() <= 16, also precomputes and caches the per-subspace shifted 8-bit
     * quantized LUT used by @c PrecomputedTable::distance_to_packed_codes_quick_adc and
     * @c PrecomputedTable::distance_to_codes_quick_adc.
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

        if (k_count <= 16U) {
            float max_span = 0.0f;
            float base_offset = 0.0f;
            bool all_finite = true;
            std::vector<float> row_mins(m_count, 0.0f);

            for (std::size_t m = 0U; m < m_count; ++m) {
                const float* row = result.table_.data() + m * detail::kPQTableStride;
                if (!std::isfinite(row[0])) {
                    all_finite = false;
                    break;
                }
                float row_min = row[0];
                float row_max = row[0];
                for (std::size_t c = 1U; c < k_count; ++c) {
                    if (!std::isfinite(row[c])) {
                        all_finite = false;
                        break;
                    }
                    row_min = std::min(row_min, row[c]);
                    row_max = std::max(row_max, row[c]);
                }
                if (!all_finite) {
                    break;
                }
                row_mins[m] = row_min;
                max_span = std::max(max_span, row_max - row_min);
                base_offset += row_min;
            }

            if (all_finite && std::isfinite(max_span) && std::isfinite(base_offset)) {
                result.qlut_offset_ = base_offset;
                result.qlut_valid_ = true;
                if (max_span <= 1e-12f) {
                    result.qlut_constant_ = true;
                    result.qlut_scale_ = 0.0f;
                } else {
                    const float inv_scale = 255.0f / max_span;
                    result.qlut_scale_ = max_span / 255.0f;
                    result.qlut_.assign(m_count * 16U, std::uint8_t{0U});
                    for (std::size_t m = 0U; m < m_count; ++m) {
                        const float* row = result.table_.data() + m * detail::kPQTableStride;
                        const float row_min = row_mins[m];
                        for (std::size_t c = 0U; c < k_count; ++c) {
                            const float q =
                                std::clamp((row[c] - row_min) * inv_scale, 0.0f, 255.0f);
                            result.qlut_[m * 16U + c] = static_cast<std::uint8_t>(std::lround(q));
                        }
                    }
                }
            }
        }

        return result;
    }

    [[nodiscard]] std::size_t dimension() const noexcept {
        return dim_;
    }

    [[nodiscard]] std::size_t num_subvectors() const noexcept {
        return (dim_ == 0U) ? 0U : config_.num_subvectors;
    }

    [[nodiscard]] std::size_t num_centroids() const noexcept {
        return (dim_ == 0U) ? 0U : config_.num_centroids;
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
            out_code[m] = detail::find_nearest_centroid_soa(x_sub, cb_t, k_count, k_pad_, d);
        }
    }

    void train_subspace(std::size_t m, const float* training_vectors, std::size_t num_vectors,
                        std::size_t k_count, std::size_t d, std::size_t max_iters) {
        // 1. Pack subspace m into a contiguous [sample_n, d] buffer for sequential cache access.
        std::size_t sample_n = num_vectors;
        if (config_.max_points_per_centroid > 0U) {
            const std::size_t cap = (k_count > std::numeric_limits<std::size_t>::max() /
                                                   config_.max_points_per_centroid)
                                        ? std::numeric_limits<std::size_t>::max()
                                        : (k_count * config_.max_points_per_centroid);
            sample_n = std::min(num_vectors, cap);
        }
        std::vector<float> sub_data(sample_n * d);
        const std::size_t offset = m * d;

        detail::SplitMix64 rng(config_.seed ^
                               (static_cast<std::uint64_t>(m + 1U) * 0x9E3779B97F4A7C15ULL));
        if (sample_n == num_vectors) {
            for (std::size_t i = 0U; i < num_vectors; ++i) {
                std::memcpy(sub_data.data() + i * d, training_vectors + i * dim_ + offset,
                            d * sizeof(float));
            }
        } else {
            for (std::size_t i = 0U; i < sample_n; ++i) {
                const std::size_t start = static_cast<std::size_t>(
                    (static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(num_vectors)) /
                    static_cast<std::uint64_t>(sample_n));
                const std::size_t end = static_cast<std::size_t>(
                    (static_cast<std::uint64_t>(i + 1U) * static_cast<std::uint64_t>(num_vectors)) /
                    static_cast<std::uint64_t>(sample_n));
                const std::size_t span = (end > start) ? (end - start) : 1U;
                const std::size_t pick = start + ((span > 1U) ? rng.next_index(span) : 0U);
                std::memcpy(sub_data.data() + i * d, training_vectors + pick * dim_ + offset,
                            d * sizeof(float));
            }
        }

        float* centroids = codebooks_.data() + m * k_count * d;
        float* centroids_t = codebooks_t_.data() + m * d * k_pad_;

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

        // Reusable per-subspace accumulators (double precision prevents drift on large offsets/N).
        std::vector<double> new_sums(k_count * d, 0.0);
        std::vector<std::size_t> counts(k_count, 0U);

        constexpr float kConvergenceEps = 1e-6f;

        // 3. Lloyd's k-means iterations with direct SoA SIMD argmin & empty-cluster splitting.
        for (std::size_t iter = 0U; iter < max_iters; ++iter) {
            detail::build_transposed_centroids(centroids, k_count, k_pad_, d, centroids_t);

            std::fill(new_sums.begin(), new_sums.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0U);

            for (std::size_t i = 0U; i < sample_n; ++i) {
                const float* x = sub_data.data() + i * d;
                const std::size_t cid = static_cast<std::size_t>(
                    detail::find_nearest_centroid_soa(x, centroids_t, k_count, k_pad_, d));
                counts[cid] += 1U;
                double* sum_dst = new_sums.data() + cid * d;
                for (std::size_t j = 0U; j < d; ++j) {
                    sum_dst[j] += static_cast<double>(x[j]);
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
                const double inv_cnt = 1.0 / static_cast<double>(counts[c]);
                float* dst = centroids + c * d;
                const double* src = new_sums.data() + c * d;
                float shift = 0.0f;
                for (std::size_t j = 0U; j < d; ++j) {
                    const float updated = static_cast<float>(src[j] * inv_cnt);
                    const float delta = updated - dst[j];
                    shift += delta * delta;
                    dst[j] = updated;
                }
                max_shift = std::max(max_shift, shift);
            }

            // Recover empty clusters by splitting the largest populated cluster (FAISS strategy).
            // Skip on the final iteration so populated centroids stay at their converged means.
            if (empty_clusters > 0U && sample_n >= k_count && (iter + 1U) < max_iters) {
                constexpr float kSplitRelEps = 1e-6f;
                constexpr float kSplitAbsEps = 1e-5f;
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
                    std::uint64_t sign_bits = rng.next();
                    for (std::size_t j = 0U; j < d; ++j) {
                        if ((j & 63U) == 0U && j > 0U) {
                            sign_bits = rng.next();
                        }
                        const float step = std::max(std::fabs(src[j]) * kSplitRelEps, kSplitAbsEps);
                        const float perturb =
                            (((sign_bits >> (j & 63U)) & 1ULL) == 0ULL) ? step : -step;
                        dst[j] = src[j] + perturb;
                        src[j] = src[j] - perturb;
                    }
                    counts[c] = counts[largest] / 2U;
                    counts[largest] -= counts[c];
                    max_shift = std::max(max_shift, kConvergenceEps);
                }
            }

            if (max_shift < kConvergenceEps) {
                break;
            }
        }

        // Refresh transposed SoA codebooks for fast encode() / encode_batch().
        detail::build_transposed_centroids(centroids, k_count, k_pad_, d, centroids_t);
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
};

} // namespace algoat::ann

#ifdef ALGOAT_PQ_HAS_AVX2
#undef ALGOAT_PQ_HAS_AVX2
#endif
#ifdef ALGOAT_PQ_HAS_NEON
#undef ALGOAT_PQ_HAS_NEON
#endif

#include "algoat/ann/product_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using algoat::ann::PQConfig;
using algoat::ann::ProductQuantizer;

float exact_l2_sqr(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0f;
    for (std::size_t i = 0U; i < a.size(); ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

std::vector<float> make_clustered_data(std::size_t n, std::size_t dim, std::size_t num_clusters,
                                       std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> center_dist(-10.0f, 10.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.15f);

    std::vector<float> centers(num_clusters * dim);
    for (float& v : centers) {
        v = center_dist(rng);
    }

    std::vector<float> data(n * dim);
    for (std::size_t i = 0U; i < n; ++i) {
        const std::size_t c = i % num_clusters;
        for (std::size_t j = 0U; j < dim; ++j) {
            data[i * dim + j] = centers[c * dim + j] + noise_dist(rng);
        }
    }
    return data;
}

TEST(ProductQuantizerTest, ConfigValidationAndUntrainedGuards) {
    EXPECT_THROW((void)ProductQuantizer(0U), std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{0U, 256U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{10U, 256U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 0U, 10U, 1ULL}), std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 257U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 16U, 0U, 1ULL}), std::invalid_argument);

    ProductQuantizer pq(64U, PQConfig{8U, 16U, 5U, 42ULL});
    EXPECT_FALSE(pq.is_trained());
    std::vector<float> vec(64U, 0.0f);
    std::vector<std::uint8_t> code(8U, 0U);
    EXPECT_THROW(pq.encode(vec, code), std::logic_error);
    EXPECT_THROW(pq.decode(code, vec), std::logic_error);
    EXPECT_THROW((void)pq.precompute_adc_table(vec), std::logic_error);
    EXPECT_THROW(pq.train(vec, 0U), std::invalid_argument);
    EXPECT_THROW(pq.train(std::span<const float>{vec.data(), 32U}, 1U), std::invalid_argument);
}

TEST(ProductQuantizerTest, ThirtyTwoXCompressionAndAdcMatchesDecodedL2) {
    constexpr std::size_t kDim = 128U;
    constexpr std::size_t kM = 16U;
    constexpr std::size_t kN = 2048U;

    const auto data = make_clustered_data(kN, kDim, 32U, 12345ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, 256U, 15U, 42ULL});

    EXPECT_EQ(pq.dimension(), kDim);
    EXPECT_EQ(pq.num_subvectors(), kM);
    EXPECT_EQ(pq.code_size_bytes(), 16U);
    // 128 floats (512 bytes) -> 16 bytes = 32x compression
    EXPECT_EQ((kDim * sizeof(float)) / pq.code_size_bytes(), 32U);

    pq.train(data, kN);
    EXPECT_TRUE(pq.is_trained());

    std::vector<std::uint8_t> codes(kN * kM);
    pq.encode_batch(data, kN, codes);

    // Verify encode_batch matches single-vector encode
    std::vector<std::uint8_t> single_code(kM);
    for (std::size_t i = 0U; i < 64U; ++i) {
        pq.encode(std::span<const float>{data.data() + i * kDim, kDim}, single_code);
        for (std::size_t m = 0U; m < kM; ++m) {
            EXPECT_EQ(codes[i * kM + m], single_code[m]);
        }
    }

    // Verify ADC table distance matches exact L2 distance to decoded vector
    const std::span<const float> query{data.data(), kDim};
    const auto table = pq.precompute_adc_table(query);
    std::vector<float> batch_dists(kN);
    table.distance_to_codes(codes, kN, batch_dists);

    std::vector<float> decoded(kDim);
    for (std::size_t i = 0U; i < 128U; ++i) {
        const std::span<const std::uint8_t> code{codes.data() + i * kM, kM};
        const float adc_dist = table.distance_to_code(code);
        EXPECT_FLOAT_EQ(adc_dist, batch_dists[i]);

        pq.decode(code, decoded);
        const float ref_dist = exact_l2_sqr(query, decoded);
        EXPECT_NEAR(adc_dist, ref_dist, std::max(1e-3f, ref_dist * 1e-4f));
    }
}

TEST(ProductQuantizerTest, ExactReconstructionWhenDistinctVectorsAtMostK) {
    constexpr std::size_t kDim = 32U;
    constexpr std::size_t kM = 4U;
    constexpr std::size_t kClusters = 8U;

    std::mt19937_64 rng(99ULL);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> prototypes(kClusters * kDim);
    for (float& v : prototypes) {
        v = dist(rng);
    }

    // Repeat the 8 exact prototypes 16 times (zero noise)
    std::vector<float> data(kClusters * 16U * kDim);
    for (std::size_t r = 0U; r < 16U; ++r) {
        std::copy(prototypes.begin(), prototypes.end(), data.begin() + r * prototypes.size());
    }

    ProductQuantizer pq(kDim, PQConfig{kM, kClusters, 25U, 7ULL});
    pq.train(data, kClusters * 16U);

    std::vector<std::uint8_t> code(kM);
    std::vector<float> recon(kDim);
    for (std::size_t c = 0U; c < kClusters; ++c) {
        const std::span<const float> orig{prototypes.data() + c * kDim, kDim};
        pq.encode(orig, code);
        pq.decode(code, recon);
        EXPECT_LT(exact_l2_sqr(orig, recon), 1e-3f);
    }
}

TEST(ProductQuantizerTest, QuickAdcFourBitMatchesExactAdcClosely) {
    constexpr std::size_t kDim = 64U;
    constexpr std::size_t kM = 8U;
    constexpr std::size_t kK = 16U; // 4-bit codes -> exercises AVX2 vpshufb path
    constexpr std::size_t kN = 200U;

    const auto data = make_clustered_data(kN, kDim, 12U, 777ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, kK, 15U, 11ULL});
    pq.train(data, kN);

    std::vector<std::uint8_t> codes(kN * kM);
    pq.encode_batch(data, kN, codes);

    const std::span<const float> query{data.data() + 3U * kDim, kDim};
    const auto table = pq.precompute_adc_table(query);

    std::vector<float> exact_dists(kN);
    std::vector<float> quick_dists(kN);
    table.distance_to_codes(codes, kN, exact_dists);
    table.distance_to_codes_quick_adc(codes, kN, quick_dists);

    float max_dist = *std::max_element(exact_dists.begin(), exact_dists.end());
    const float tol = std::max(0.5f, max_dist * 0.03f);
    for (std::size_t i = 0U; i < kN; ++i) {
        EXPECT_NEAR(quick_dists[i], exact_dists[i], tol) << "Mismatch at index " << i;
    }
}

TEST(ProductQuantizerTest, DeterministicTrainingSmallNAndOddSubDim) {
    // Non-multiple-of-8 sub_dim (d = 5) and num_vectors < num_centroids
    constexpr std::size_t kDim = 15U;
    constexpr std::size_t kM = 3U;
    constexpr std::size_t kN = 5U;

    const auto data = make_clustered_data(kN, kDim, 5U, 555ULL);
    ProductQuantizer pq_a(kDim, PQConfig{kM, 32U, 10U, 101ULL});
    ProductQuantizer pq_b(kDim, PQConfig{kM, 32U, 10U, 101ULL});
    pq_a.train(data, kN);
    pq_b.train(data, kN);

    std::vector<std::uint8_t> codes_a(kN * kM);
    std::vector<std::uint8_t> codes_b(kN * kM);
    pq_a.encode_batch(data, kN, codes_a);
    pq_b.encode_batch(data, kN, codes_b);
    EXPECT_EQ(codes_a, codes_b);

    const std::span<const float> q{data.data(), kDim};
    const auto tbl_a = pq_a.precompute_adc_table(q);
    const auto tbl_b = pq_b.precompute_adc_table(q);
    EXPECT_FLOAT_EQ(tbl_a.distance_to_code(std::span<const std::uint8_t>{codes_a.data(), kM}),
                    tbl_b.distance_to_code(std::span<const std::uint8_t>{codes_b.data(), kM}));
}

TEST(ProductQuantizerTest, NearestNeighborRecallOnClusteredVectors) {
    constexpr std::size_t kDim = 64U;
    constexpr std::size_t kM = 8U;
    constexpr std::size_t kN = 1024U;

    const auto data = make_clustered_data(kN, kDim, 32U, 2026ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, 64U, 20U, 42ULL});
    pq.train(data, kN);

    std::vector<std::uint8_t> codes(kN * kM);
    pq.encode_batch(data, kN, codes);

    // Query vector 0 should rank its own cluster near the very top under ADC
    const std::span<const float> query{data.data(), kDim};
    const auto table = pq.precompute_adc_table(query);
    std::vector<float> adc_dists(kN);
    table.distance_to_codes(codes, kN, adc_dists);

    std::vector<std::size_t> exact_order(kN);
    std::vector<std::size_t> adc_order(kN);
    std::iota(exact_order.begin(), exact_order.end(), 0U);
    std::iota(adc_order.begin(), adc_order.end(), 0U);

    std::vector<float> exact_dists(kN);
    for (std::size_t i = 0U; i < kN; ++i) {
        exact_dists[i] = exact_l2_sqr(query, std::span<const float>{data.data() + i * kDim, kDim});
    }

    std::partial_sort(exact_order.begin(), exact_order.begin() + 10, exact_order.end(),
                      [&](std::size_t a, std::size_t b) {
                          return exact_dists[a] < exact_dists[b];
                      });
    std::partial_sort(adc_order.begin(), adc_order.begin() + 10, adc_order.end(),
                      [&](std::size_t a, std::size_t b) { return adc_dists[a] < adc_dists[b]; });

    // Top-1 exact neighbor (query itself, index 0) must appear in ADC top-10
    const bool found_self =
        std::find(adc_order.begin(), adc_order.begin() + 10, exact_order[0]) !=
        (adc_order.begin() + 10);
    EXPECT_TRUE(found_self);
}

} // namespace

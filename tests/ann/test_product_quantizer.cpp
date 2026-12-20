#include "algoat/ann/product_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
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
                                       std::uint64_t seed, float offset = 0.0f,
                                       float noise_std = 0.15f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> center_dist(-10.0f, 10.0f);
    std::normal_distribution<float> noise_dist(0.0f, noise_std);

    std::vector<float> centers(num_clusters * dim);
    for (float& v : centers) {
        v = offset + center_dist(rng);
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

TEST(ProductQuantizerTest, DefaultConstructedAndValidationGuards) {
    ProductQuantizer empty_pq;
    EXPECT_EQ(empty_pq.dimension(), 0U);
    EXPECT_EQ(empty_pq.num_subvectors(), 0U);
    EXPECT_EQ(empty_pq.num_centroids(), 0U);
    EXPECT_EQ(empty_pq.code_size_bytes(), 0U);
    EXPECT_EQ(empty_pq.packed_quick_adc_size_bytes(32U), 0U);
    EXPECT_FALSE(empty_pq.is_trained());

    std::vector<float> vec(64U, 0.0f);
    std::vector<std::uint8_t> code(8U, 0U);
    std::vector<std::uint8_t> packed(128U, 0U);
    EXPECT_THROW(empty_pq.train(vec, 1U), std::logic_error);
    EXPECT_THROW(empty_pq.encode(vec, code), std::logic_error);
    EXPECT_THROW(empty_pq.encode_batch(vec, 1U, code), std::logic_error);
    EXPECT_THROW(empty_pq.decode(code, vec), std::logic_error);
    EXPECT_THROW((void)empty_pq.precompute_adc_table(vec), std::logic_error);
    EXPECT_THROW(empty_pq.pack_codes_quick_adc(code, 1U, packed), std::logic_error);

    EXPECT_THROW((void)ProductQuantizer(0U), std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{0U, 256U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{10U, 256U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 0U, 10U, 1ULL}), std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 257U, 10U, 1ULL}),
                 std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(128U, PQConfig{8U, 16U, 0U, 1ULL}), std::invalid_argument);
    EXPECT_THROW((void)ProductQuantizer(std::numeric_limits<std::size_t>::max() - 7U,
                                        PQConfig{1U, 16U, 5U, 1ULL}),
                 std::invalid_argument);

    ProductQuantizer pq(64U, PQConfig{8U, 16U, 5U, 42ULL});
    EXPECT_FALSE(pq.is_trained());
    EXPECT_THROW(pq.encode(vec, code), std::logic_error);
    EXPECT_THROW(pq.encode_batch(vec, 1U, code), std::logic_error);
    EXPECT_THROW(pq.decode(code, vec), std::logic_error);
    EXPECT_THROW((void)pq.precompute_adc_table(vec), std::logic_error);
    EXPECT_THROW(pq.train(vec, 0U), std::invalid_argument);
    EXPECT_THROW(pq.train(std::span<const float>{vec.data(), 32U}, 1U), std::invalid_argument);

    pq.train(vec, 1U);
    EXPECT_NO_THROW(pq.encode_batch(std::span<const float>{}, 0U, std::span<std::uint8_t>{}));
    EXPECT_THROW(pq.encode_batch(std::span<const float>{vec.data(), 32U}, 1U, code),
                 std::invalid_argument);
    EXPECT_THROW(pq.encode_batch(vec, 1U, std::span<std::uint8_t>{code.data(), 4U}),
                 std::invalid_argument);

    std::vector<std::uint8_t> bad_code(8U, 0U);
    bad_code[3] = 16U; // == num_centroids()
    EXPECT_THROW(pq.decode(bad_code, vec), std::out_of_range);

    std::vector<std::uint8_t> small_packed(pq.packed_quick_adc_size_bytes(1U));
    EXPECT_THROW(pq.pack_codes_quick_adc(bad_code, 1U, small_packed), std::out_of_range);
    EXPECT_THROW(
        pq.pack_codes_quick_adc(code, 1U, std::span<std::uint8_t>{small_packed.data(), 1U}),
        std::invalid_argument);

    const auto tbl = pq.precompute_adc_table(vec);
    std::vector<float> dists(1U);
    EXPECT_NO_THROW(tbl.distance_to_codes(std::span<const std::uint8_t>{}, 0U, std::span<float>{}));
    EXPECT_NO_THROW(
        tbl.distance_to_codes_quick_adc(std::span<const std::uint8_t>{}, 0U, std::span<float>{}));
    EXPECT_NO_THROW(tbl.distance_to_packed_codes_quick_adc(std::span<const std::uint8_t>{}, 0U,
                                                           std::span<float>{}));
    EXPECT_THROW(tbl.distance_to_codes(std::span<const std::uint8_t>{code.data(), 4U}, 1U, dists),
                 std::invalid_argument);
    EXPECT_THROW(tbl.distance_to_packed_codes_quick_adc(
                     std::span<const std::uint8_t>{small_packed.data(), 1U}, 1U, dists),
                 std::invalid_argument);

    ProductQuantizer pq_8bit(64U, PQConfig{8U, 32U, 3U, 42ULL});
    pq_8bit.train(vec, 1U);
    EXPECT_THROW(pq_8bit.pack_codes_quick_adc(code, 1U, small_packed), std::logic_error);
    const auto tbl_8bit = pq_8bit.precompute_adc_table(vec);
    EXPECT_THROW(tbl_8bit.distance_to_packed_codes_quick_adc(small_packed, 1U, dists),
                 std::logic_error);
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

TEST(ProductQuantizerTest, LargeOffsetVectorsAvoidCancellationAndSplitAccurately) {
    // Vectors clustered tightly around +1e4f with ~0.1f spacing: naive 0.5*||c||^2 - x.c
    // suffers catastrophic float32 cancellation and scale-blind additive 1e-4f split fails.
    constexpr std::size_t kDim = 32U;
    constexpr std::size_t kM = 4U;
    constexpr std::size_t kClusters = 8U;

    std::mt19937_64 rng(777ULL);
    std::uniform_real_distribution<float> delta_dist(-0.5f, 0.5f);
    std::vector<float> prototypes(kClusters * kDim);
    for (float& v : prototypes) {
        v = 10000.0f + delta_dist(rng);
    }

    std::vector<float> data(kClusters * 16U * kDim);
    for (std::size_t r = 0U; r < 16U; ++r) {
        std::copy(prototypes.begin(), prototypes.end(), data.begin() + r * prototypes.size());
    }

    ProductQuantizer pq(kDim, PQConfig{kM, kClusters, 25U, 13ULL, 0U});
    pq.train(data, kClusters * 16U);

    std::vector<std::uint8_t> code(kM);
    std::vector<float> recon(kDim);
    for (std::size_t c = 0U; c < kClusters; ++c) {
        const std::span<const float> orig{prototypes.data() + c * kDim, kDim};
        pq.encode(orig, code);
        pq.decode(code, recon);
        EXPECT_LT(exact_l2_sqr(orig, recon), 1e-2f);

        // Verify argmin optimality: encoded code achieves minimum L2 across all K centroids.
        const auto tbl = pq.precompute_adc_table(orig);
        const float chosen_dist = tbl.distance_to_code(code);
        for (std::size_t m = 0U; m < kM; ++m) {
            std::vector<std::uint8_t> alt = code;
            for (std::size_t k = 0U; k < kClusters; ++k) {
                alt[m] = static_cast<std::uint8_t>(k);
                EXPECT_LE(chosen_dist, tbl.distance_to_code(alt) + 1e-3f);
            }
        }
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

TEST(ProductQuantizerTest, QuickAdcFourBitPackedAndUnpackedEdgeCases) {
    // Test both even M=8 and odd M=5 across multiple sizes including tails < 32 and non-multiples
    for (const std::size_t m : {std::size_t{8U}, std::size_t{5U}}) {
        const std::size_t dim = m * 8U;
        constexpr std::size_t kK = 16U;
        constexpr std::size_t kMaxN = 200U;

        const auto data = make_clustered_data(kMaxN, dim, 12U, 777ULL + m);
        ProductQuantizer pq(dim, PQConfig{m, kK, 15U, 11ULL});
        pq.train(data, kMaxN);

        const std::span<const float> query{data.data() + 3U * dim, dim};
        const auto table = pq.precompute_adc_table(query);

        for (const std::size_t n :
             {std::size_t{1U}, std::size_t{17U}, std::size_t{31U}, std::size_t{33U}, kMaxN}) {
            std::vector<std::uint8_t> codes(n * m);
            pq.encode_batch(std::span<const float>{data.data(), n * dim}, n, codes);

            std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(n));
            pq.pack_codes_quick_adc(codes, n, packed);

            std::vector<float> exact_dists(n);
            std::vector<float> quick_unpacked(n);
            std::vector<float> quick_packed(n);
            table.distance_to_codes(codes, n, exact_dists);
            table.distance_to_codes_quick_adc(codes, n, quick_unpacked);
            table.distance_to_packed_codes_quick_adc(packed, n, quick_packed);

            const float max_dist = *std::max_element(exact_dists.begin(), exact_dists.end());
            const float tol = std::max(0.5f, max_dist * 0.03f);
            for (std::size_t i = 0U; i < n; ++i) {
                EXPECT_NEAR(quick_unpacked[i], exact_dists[i], tol)
                    << "Unpacked mismatch at m=" << m << " n=" << n << " i=" << i;
                EXPECT_NEAR(quick_packed[i], exact_dists[i], tol)
                    << "Packed mismatch at m=" << m << " n=" << n << " i=" << i;
            }
        }
    }

    // Constant-range Quick-ADC (all vectors identical => range == 0)
    {
        constexpr std::size_t kDim = 32U;
        constexpr std::size_t kM = 8U;
        constexpr std::size_t kN = 40U;
        std::vector<float> const_data(kN * kDim, 3.5f);
        ProductQuantizer pq(kDim, PQConfig{kM, 8U, 5U, 1ULL});
        pq.train(const_data, kN);

        std::vector<std::uint8_t> codes(kN * kM);
        pq.encode_batch(const_data, kN, codes);
        std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(kN));
        pq.pack_codes_quick_adc(codes, kN, packed);

        std::vector<float> query(kDim, 1.5f);
        const auto tbl = pq.precompute_adc_table(query);
        std::vector<float> exact(kN);
        std::vector<float> q_unpacked(kN);
        std::vector<float> q_packed(kN);
        tbl.distance_to_codes(codes, kN, exact);
        tbl.distance_to_codes_quick_adc(codes, kN, q_unpacked);
        tbl.distance_to_packed_codes_quick_adc(packed, kN, q_packed);
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_NEAR(q_unpacked[i], exact[i], 1e-4f);
            EXPECT_NEAR(q_packed[i], exact[i], 1e-4f);
        }
    }

    // K > 16 fallback for distance_to_codes_quick_adc matches exact ADC
    {
        constexpr std::size_t kDim = 32U;
        constexpr std::size_t kM = 4U;
        constexpr std::size_t kN = 64U;
        const auto data = make_clustered_data(kN, kDim, 20U, 321ULL);
        ProductQuantizer pq(kDim, PQConfig{kM, 32U, 10U, 5ULL});
        pq.train(data, kN);
        std::vector<std::uint8_t> codes(kN * kM);
        pq.encode_batch(data, kN, codes);
        const auto tbl = pq.precompute_adc_table(std::span<const float>{data.data(), kDim});
        std::vector<float> exact(kN);
        std::vector<float> quick(kN);
        tbl.distance_to_codes(codes, kN, exact);
        tbl.distance_to_codes_quick_adc(codes, kN, quick);
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_FLOAT_EQ(quick[i], exact[i]);
        }
    }
}

TEST(ProductQuantizerTest, BoundaryConfigsSingleCentroidSingleSubspaceAndLargeM) {
    // K = 1, M = 1
    {
        constexpr std::size_t kDim = 8U;
        constexpr std::size_t kN = 32U;
        const auto data = make_clustered_data(kN, kDim, 4U, 88ULL);
        ProductQuantizer pq(kDim, PQConfig{1U, 1U, 5U, 42ULL});
        pq.train(data, kN);

        std::vector<std::uint8_t> codes(kN, 255U);
        pq.encode_batch(data, kN, codes);
        for (const std::uint8_t c : codes) {
            EXPECT_EQ(c, 0U);
        }
        const auto tbl = pq.precompute_adc_table(std::span<const float>{data.data(), kDim});
        std::vector<float> dists(kN);
        tbl.distance_to_codes_quick_adc(codes, kN, dists);
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_FLOAT_EQ(dists[i],
                            tbl.distance_to_code(std::span<const std::uint8_t>{&codes[i], 1U}));
        }
    }

    // M = 260 (> 257): verifies Quick-ADC avoids uint16_t accumulator overflow
    {
        constexpr std::size_t kM = 260U;
        constexpr std::size_t kDim = 260U;
        constexpr std::size_t kN = 40U;
        const auto data = make_clustered_data(kN, kDim, 8U, 999ULL);
        ProductQuantizer pq(kDim, PQConfig{kM, 16U, 5U, 7ULL});
        pq.train(data, kN);

        std::vector<std::uint8_t> codes(kN * kM);
        pq.encode_batch(data, kN, codes);
        std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(kN));
        pq.pack_codes_quick_adc(codes, kN, packed);

        const auto tbl = pq.precompute_adc_table(std::span<const float>{data.data(), kDim});
        std::vector<float> exact(kN);
        std::vector<float> q_unpacked(kN);
        std::vector<float> q_packed(kN);
        tbl.distance_to_codes(codes, kN, exact);
        tbl.distance_to_codes_quick_adc(codes, kN, q_unpacked);
        tbl.distance_to_packed_codes_quick_adc(packed, kN, q_packed);
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_NEAR(q_unpacked[i], exact[i], std::max(1e-3f, exact[i] * 1e-4f));
            EXPECT_NEAR(q_packed[i], exact[i], std::max(1e-3f, exact[i] * 1e-4f));
        }
    }
}

TEST(ProductQuantizerTest, RetrainingReplacesCodebooksCleanly) {
    constexpr std::size_t kDim = 32U;
    constexpr std::size_t kM = 4U;
    constexpr std::size_t kN = 64U;

    const auto data_a = make_clustered_data(kN, kDim, 4U, 101ULL, -50.0f, 0.05f);
    const auto data_b = make_clustered_data(kN, kDim, 4U, 202ULL, +50.0f, 0.05f);

    ProductQuantizer pq(kDim, PQConfig{kM, 8U, 10U, 42ULL});
    pq.train(data_a, kN);
    EXPECT_TRUE(pq.is_trained());

    pq.train(data_b, kN);
    EXPECT_TRUE(pq.is_trained());

    std::vector<std::uint8_t> code(kM);
    std::vector<float> recon(kDim);
    const std::span<const float> probe{data_b.data(), kDim};
    pq.encode(probe, code);
    pq.decode(code, recon);
    EXPECT_LT(exact_l2_sqr(probe, recon), 1.0f);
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

TEST(ProductQuantizerTest, NearestNeighborRecallOnHeldOutQueries) {
    constexpr std::size_t kDim = 64U;
    constexpr std::size_t kM = 8U;
    constexpr std::size_t kDbN = 1024U;
    constexpr std::size_t kNumQueries = 50U;
    constexpr std::size_t kClusters = 128U;

    // Generate clusters and draw both DB vectors and held-out queries from the same distribution
    std::mt19937_64 rng(2026ULL);
    std::uniform_real_distribution<float> center_dist(-10.0f, 10.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.2f);

    std::vector<float> centers(kClusters * kDim);
    for (float& v : centers) {
        v = center_dist(rng);
    }

    std::vector<float> db(kDbN * kDim);
    for (std::size_t i = 0U; i < kDbN; ++i) {
        const std::size_t c = i % kClusters;
        for (std::size_t j = 0U; j < kDim; ++j) {
            db[i * kDim + j] = centers[c * kDim + j] + noise_dist(rng);
        }
    }

    std::vector<float> queries(kNumQueries * kDim);
    for (std::size_t q = 0U; q < kNumQueries; ++q) {
        const std::size_t c = q % kClusters;
        for (std::size_t j = 0U; j < kDim; ++j) {
            queries[q * kDim + j] = centers[c * kDim + j] + noise_dist(rng);
        }
    }

    ProductQuantizer pq(kDim, PQConfig{kM, 128U, 20U, 42ULL});
    pq.train(db, kDbN);

    std::vector<std::uint8_t> codes(kDbN * kM);
    pq.encode_batch(db, kDbN, codes);

    std::size_t hits = 0U;
    std::vector<float> adc_dists(kDbN);
    std::vector<float> exact_dists(kDbN);
    std::vector<std::size_t> exact_order(kDbN);
    std::vector<std::size_t> adc_order(kDbN);

    for (std::size_t q = 0U; q < kNumQueries; ++q) {
        const std::span<const float> query{queries.data() + q * kDim, kDim};
        const auto table = pq.precompute_adc_table(query);
        table.distance_to_codes(codes, kDbN, adc_dists);

        for (std::size_t i = 0U; i < kDbN; ++i) {
            exact_dists[i] =
                exact_l2_sqr(query, std::span<const float>{db.data() + i * kDim, kDim});
        }
        std::iota(exact_order.begin(), exact_order.end(), 0U);
        std::iota(adc_order.begin(), adc_order.end(), 0U);

        std::partial_sort(
            exact_order.begin(), exact_order.begin() + 1, exact_order.end(),
            [&](std::size_t a, std::size_t b) { return exact_dists[a] < exact_dists[b]; });
        std::partial_sort(
            adc_order.begin(), adc_order.begin() + 10, adc_order.end(),
            [&](std::size_t a, std::size_t b) { return adc_dists[a] < adc_dists[b]; });

        if (std::find(adc_order.begin(), adc_order.begin() + 10, exact_order[0]) !=
            (adc_order.begin() + 10)) {
            ++hits;
        }
    }

    const double recall_at_10 = static_cast<double>(hits) / static_cast<double>(kNumQueries);
    EXPECT_GE(recall_at_10, 0.90);
}

} // namespace

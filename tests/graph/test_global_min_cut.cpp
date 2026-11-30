#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/global_min_cut.hpp"
#include "global_min_cut_test_utils.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef __has_feature
#define __has_feature(x) 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0U};

class ScopedAllocCounter {
public:
    ScopedAllocCounter() noexcept {
        g_alloc_count.store(0U, std::memory_order_relaxed);
        g_count_allocs.store(true, std::memory_order_seq_cst);
    }

    ~ScopedAllocCounter() {
        stop();
    }

    ScopedAllocCounter(const ScopedAllocCounter&) = delete;
    ScopedAllocCounter& operator=(const ScopedAllocCounter&) = delete;

    [[nodiscard]] std::size_t count() const noexcept {
        return g_alloc_count.load(std::memory_order_seq_cst);
    }

    void stop() noexcept {
        g_count_allocs.store(false, std::memory_order_seq_cst);
    }
};

} // namespace

void* operator new(std::size_t size) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
    void* ptr = std::malloc(size == 0U ? 1U : size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t /*size*/) noexcept {
    std::free(ptr);
}

void* operator new(std::size_t size, std::align_val_t align) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
    const std::size_t raw_align = static_cast<std::size_t>(align);
    if (raw_align == 0U || (raw_align & (raw_align - 1U)) != 0U) {
        throw std::bad_alloc();
    }
    const std::size_t adj_align = std::max<std::size_t>(raw_align, sizeof(void*));
    const std::size_t req = (size == 0U) ? 1U : size;
    if (req > std::numeric_limits<std::size_t>::max() - adj_align) {
        throw std::bad_alloc();
    }
    const std::size_t padded = (req + adj_align - 1U) & ~(adj_align - 1U);
#ifdef _WIN32
    void* ptr = ::_aligned_malloc(padded, adj_align);
#else
    void* ptr = std::aligned_alloc(adj_align, padded);
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr, std::align_val_t /*align*/) noexcept {
#ifdef _WIN32
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void operator delete(void* ptr, std::size_t /*size*/, std::align_val_t align) noexcept {
    operator delete(ptr, align);
}
#endif

namespace {

using algoat::graph::CSRGraph;
using algoat::graph::global_min_cut;
using algoat::graph::GlobalMinCutResult;
using algoat::graph::VertexId;

} // namespace

TEST(GlobalMinCutTest, RejectsDirectedGraph) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/true);
    const std::vector<int64_t> weights(g.num_edges(), 1);

    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, weights)), std::invalid_argument);
}

TEST(GlobalMinCutTest, RejectsFewerThanTwoVertices) {
    const auto empty = CSRGraph<void>::build_from_edges(0, {}, /*directed=*/false);
    const std::vector<int64_t> empty_w;
    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(empty, empty_w)), std::invalid_argument);

    const auto single = CSRGraph<void>::build_from_edges(1, {}, /*directed=*/false);
    const std::vector<int64_t> single_w;
    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(single, single_w)),
                 std::invalid_argument);
}

TEST(GlobalMinCutTest, RejectsMismatchedEdgeWeightsSize) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/false);
    const std::vector<int64_t> too_short(g.num_edges() - 1U, 1);
    const std::vector<int64_t> too_long(g.num_edges() + 1U, 1);

    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, too_short)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, too_long)), std::invalid_argument);
}

TEST(GlobalMinCutTest, RejectsNegativeAndNonFiniteWeights) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/false);

    std::vector<int64_t> neg_int(g.num_edges(), 5);
    neg_int[0] = -1;
    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, neg_int)), std::invalid_argument);

    std::vector<double> neg_dbl(g.num_edges(), 1.0);
    neg_dbl[0] = -0.5;
    EXPECT_THROW(static_cast<void>(global_min_cut<double>(g, neg_dbl)), std::invalid_argument);

    std::vector<double> nan_dbl(g.num_edges(), 1.0);
    nan_dbl[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(static_cast<void>(global_min_cut<double>(g, nan_dbl)), std::invalid_argument);

    std::vector<double> inf_dbl(g.num_edges(), 1.0);
    inf_dbl[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(global_min_cut<double>(g, inf_dbl)), std::invalid_argument);
}

TEST(GlobalMinCutTest, RejectsAsymmetricUndirectedWeights) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}, {2, 0}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/false);
    std::vector<int64_t> weights(g.num_edges(), 10);
    const auto idx_01 = g.find_out_edge_index(0, 1);
    ASSERT_TRUE(idx_01.has_value());
    weights[*idx_01] = 7; // Differs from (1 -> 0) which is 10

    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, weights)), std::invalid_argument);
}

TEST(GlobalMinCutTest, RejectsTotalWeightOverflow) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/false);
    const int64_t huge = (std::numeric_limits<int64_t>::max() / 2) + 10;
    const std::vector<int64_t> weights(g.num_edges(), huge);

    EXPECT_THROW(static_cast<void>(global_min_cut<int64_t>(g, weights)), std::overflow_error);
}

TEST(GlobalMinCutTest, TwoVertexSingleEdge) {
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {{0, 1, 42}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(2, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 42);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, TwoVertexDisconnected) {
    const auto g = CSRGraph<void>::build_from_edges(2, {}, /*directed=*/false);
    const std::vector<int64_t> weights;

    const auto res = global_min_cut<int64_t>(g, weights);
    EXPECT_EQ(res.min_cut_weight, 0);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(g, weights, res));
}

TEST(GlobalMinCutTest, IsolatedVertexAmongClique) {
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {0, 1, 10}, {0, 2, 10}, {0, 3, 10}, {1, 2, 10}, {1, 3, 10}, {2, 3, 10}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(5, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 0);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, MultiComponentDisconnectedGraph) {
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {0, 1, 5}, {1, 2, 6}, {2, 0, 7}, {3, 4, 8}, {4, 5, 9}, {5, 3, 10}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(6, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 0);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, ZeroWeightBridgeDisconnectsPositiveComponents) {
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {0, 1, 10}, {1, 2, 10}, {2, 0, 10}, {2, 3, 0}, {3, 4, 10}, {4, 5, 10}, {5, 3, 10}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(6, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 0);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, SelfLoopsIgnoredInCutWeight) {
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {0, 0, 1000}, {1, 1, 2000}, {0, 1, 7}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(2, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 7);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, StoerWagner1997CanonicalEightVertexGraph) {
    // Classic 8-vertex example from Stoer & Wagner (JACM 1997, Fig. 1) & BGL test0.
    // Unique minimum cut separates {0, 1, 4, 5} from {2, 3, 6, 7} with weight 3 + 1 = 4.
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {0, 4, 3}, {1, 4, 2}, {1, 5, 2},
        {2, 6, 2}, {3, 6, 2}, {3, 7, 2}, {4, 5, 3}, {5, 6, 1}, {6, 7, 3}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(8, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 4);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
    const std::vector<std::size_t> side_a = {0, 1, 4, 5};
    const std::vector<std::size_t> side_b = {2, 3, 6, 7};
    EXPECT_TRUE((res.partition_s == side_a && res.partition_t == side_b) ||
                (res.partition_s == side_b && res.partition_t == side_a));
}

TEST(GlobalMinCutTest, DumbbellTwoCliquesWeakBridge) {
    // Two K_5 cliques (edge weight 100, min vertex degree 400) linked by two bridges (3 + 4 = 7).
    std::vector<std::tuple<VertexId, VertexId, int64_t>> edges;
    for (VertexId u = 0; u < 5; ++u) {
        for (VertexId v = u + 1; v < 5; ++v) {
            edges.emplace_back(u, v, 100);
            edges.emplace_back(static_cast<VertexId>(u + 5), static_cast<VertexId>(v + 5), 100);
        }
    }
    edges.emplace_back(0, 5, 3);
    edges.emplace_back(4, 9, 4);

    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(10, edges);
    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 7);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
    const std::vector<std::size_t> left = {0, 1, 2, 3, 4};
    const std::vector<std::size_t> right = {5, 6, 7, 8, 9};
    EXPECT_TRUE((res.partition_s == left && res.partition_t == right) ||
                (res.partition_s == right && res.partition_t == left));
}

TEST(GlobalMinCutTest, WeightedPathAndCycle) {
    // Path 0-1-2-3-4 with minimum edge (2, 3) of weight 3.
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> path_edges = {
        {0, 1, 10}, {1, 2, 8}, {2, 3, 3}, {3, 4, 9}};
    const auto path_inst = algoat::graph::test::build_weighted_csr<int64_t>(5, path_edges);
    const auto path_res = global_min_cut<int64_t>(path_inst.graph, path_inst.weights);
    EXPECT_EQ(path_res.min_cut_weight, 3);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(path_inst.graph,
                                                                    path_inst.weights, path_res));

    // Cycle 0-1-2-3-4-0 with two lightest edges 2 and 5 -> min cut = 7.
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> cycle_edges = {
        {0, 1, 12}, {1, 2, 2}, {2, 3, 15}, {3, 4, 5}, {4, 0, 20}};
    const auto cycle_inst = algoat::graph::test::build_weighted_csr<int64_t>(5, cycle_edges);
    const auto cycle_res = global_min_cut<int64_t>(cycle_inst.graph, cycle_inst.weights);
    EXPECT_EQ(cycle_res.min_cut_weight, 7);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(cycle_inst.graph,
                                                                    cycle_inst.weights, cycle_res));
}

TEST(GlobalMinCutTest, CompleteGraphUniformWeights) {
    std::vector<std::tuple<VertexId, VertexId, int64_t>> edges;
    for (VertexId u = 0; u < 6; ++u) {
        for (VertexId v = u + 1; v < 6; ++v) {
            edges.emplace_back(u, v, 11);
        }
    }
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(6, edges);
    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight, 55);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, SupportsSignedUnsignedFloatingPointAndWeightedCSRGraph) {
    const std::vector<std::tuple<VertexId, VertexId, int32_t>> i32_edges = {
        {0, 1, 10}, {1, 2, 10}, {2, 0, 10}, {2, 3, 2}, {3, 4, 10}, {4, 5, 10}, {5, 3, 10}};
    const auto i32_inst = algoat::graph::test::build_weighted_csr<int32_t>(6, i32_edges);
    const auto i32_res = global_min_cut<int32_t>(i32_inst.graph, i32_inst.weights);
    EXPECT_EQ(i32_res.min_cut_weight, 2);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int32_t>(i32_inst.graph,
                                                                    i32_inst.weights, i32_res));

    const std::vector<std::tuple<VertexId, VertexId, uint64_t>> u64_edges = {
        {0, 1, 10000000000ULL}, {1, 2, 10000000000ULL}, {2, 0, 10000000000ULL},
        {2, 3, 123456789ULL},   {3, 4, 10000000000ULL}, {4, 5, 10000000000ULL},
        {5, 3, 10000000000ULL}};
    const auto u64_inst = algoat::graph::test::build_weighted_csr<uint64_t>(6, u64_edges);
    const auto u64_res = global_min_cut<uint64_t>(u64_inst.graph, u64_inst.weights);
    EXPECT_EQ(u64_res.min_cut_weight, 123456789ULL);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<uint64_t>(u64_inst.graph,
                                                                     u64_inst.weights, u64_res));

    const std::vector<std::tuple<VertexId, VertexId, float>> f32_edges = {
        {0, 1, 5.5F}, {1, 2, 5.5F}, {2, 0, 5.5F}, {2, 3, 0.75F},
        {3, 4, 5.5F}, {4, 5, 5.5F}, {5, 3, 5.5F}};
    const auto f32_inst = algoat::graph::test::build_weighted_csr<float>(6, f32_edges);
    const auto f32_res = global_min_cut<float>(f32_inst.graph, f32_inst.weights);
    EXPECT_FLOAT_EQ(f32_res.min_cut_weight, 0.75F);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<float>(f32_inst.graph, f32_inst.weights,
                                                                  f32_res, 1e-5));

    // Also verify passing a weighted CSRGraph<double> with its values_data() span.
    const std::vector<std::tuple<VertexId, VertexId, double>> f64_edges = {
        {0, 1, 4.25}, {1, 2, 4.25}, {2, 0, 4.25}, {2, 3, 1.125},
        {3, 4, 4.25}, {4, 5, 4.25}, {5, 3, 4.25}};
    const auto wg = CSRGraph<double>::build_from_weighted_edges(6, f64_edges, /*directed=*/false);
    const std::span<const double> w_span(wg.values_data(),
                                         static_cast<std::size_t>(wg.num_edges()));
    const auto f64_res = global_min_cut(wg, w_span);
    EXPECT_DOUBLE_EQ(f64_res.min_cut_weight, 1.125);
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<double>(wg, w_span, f64_res));
}

TEST(GlobalMinCutTest, BoostRegressionCasesWithParallelAndZeroEdges) {
    // Mirrors Boost Graph Library stoer_wagner_test.cpp test3 (including 0-weight edge {3, 4}).
    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges = {
        {5, 2, 1}, {0, 6, 3}, {5, 6, 4}, {3, 1, 6}, {0, 1, 4}, {6, 3, 1},
        {4, 6, 4}, {2, 4, 5}, {0, 2, 5}, {2, 4, 2}, {3, 4, 0}};
    const auto inst = algoat::graph::test::build_weighted_csr<int64_t>(7, edges);

    const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
    EXPECT_EQ(res.min_cut_weight,
              algoat::graph::test::BruteForceCutOracle::compute<int64_t>(inst.graph, inst.weights));
    EXPECT_EQ(res.min_cut_weight,
              algoat::graph::test::MaxFlowMinCutOracle::compute(inst.graph, inst.weights));
    EXPECT_TRUE(algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
}

TEST(GlobalMinCutTest, FiveThousandRandomIntegerGraphsMatchLemonBoostAndMaxFlowOracles) {
    std::mt19937_64 rng(0x570E2BA6176ULL);
    for (int trial = 0; trial < 5000; ++trial) {
        // Mix small (V in [2, 12], brute-force verified) and medium (V in [13, 40]) graphs.
        const std::size_t num_v = (trial < 1500) ? (2U + static_cast<std::size_t>(rng() % 11U))
                                                 : (13U + static_cast<std::size_t>(rng() % 28U));
        const int topology = trial % 3;
        const auto inst =
            algoat::graph::test::generate_random_weighted_graph<int64_t>(rng, num_v, topology);

        const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
        ASSERT_TRUE(
            algoat::graph::test::verify_cut_invariants<int64_t>(inst.graph, inst.weights, res))
            << "Invariant failed on trial " << trial;

        const int64_t bgl_w = algoat::graph::test::BGLStyleStoerWagnerOracle::compute<int64_t>(
            inst.graph, inst.weights);
        ASSERT_EQ(res.min_cut_weight, bgl_w) << "BGL oracle mismatch on trial " << trial;

        const int64_t lemon_w = algoat::graph::test::LemonStyleNagamochiIbarakiOracle::compute(
            inst.graph, inst.weights);
        ASSERT_EQ(res.min_cut_weight, lemon_w) << "LEMON oracle mismatch on trial " << trial;

        if (trial < 1500) {
            const int64_t bf_w = algoat::graph::test::BruteForceCutOracle::compute<int64_t>(
                inst.graph, inst.weights);
            ASSERT_EQ(res.min_cut_weight, bf_w) << "Brute-force mismatch on trial " << trial;
        }
        if (trial < 500) {
            const int64_t mf_w =
                algoat::graph::test::MaxFlowMinCutOracle::compute(inst.graph, inst.weights);
            ASSERT_EQ(res.min_cut_weight, mf_w) << "Max-flow mismatch on trial " << trial;
        }
    }
}

TEST(GlobalMinCutTest, FiveHundredRandomFloatingPointGraphsMatchBGLAndBruteForce) {
    std::mt19937_64 rng(0xF10A7176ULL);
    for (int trial = 0; trial < 500; ++trial) {
        const std::size_t num_v = (trial < 200) ? (2U + static_cast<std::size_t>(rng() % 10U))
                                                : (12U + static_cast<std::size_t>(rng() % 24U));
        const auto inst =
            algoat::graph::test::generate_random_weighted_graph<double>(rng, num_v, trial % 3);

        const auto res = global_min_cut<double>(inst.graph, inst.weights);
        ASSERT_TRUE(
            algoat::graph::test::verify_cut_invariants<double>(inst.graph, inst.weights, res, 1e-7))
            << "Float invariant failed on trial " << trial;

        const double bgl_w = algoat::graph::test::BGLStyleStoerWagnerOracle::compute<double>(
            inst.graph, inst.weights);
        const double tol = 1e-7 * std::max({1.0, std::abs(res.min_cut_weight), std::abs(bgl_w)});
        ASSERT_NEAR(res.min_cut_weight, bgl_w, tol)
            << "Float BGL oracle mismatch on trial " << trial;

        if (trial < 200) {
            const double bf_w =
                algoat::graph::test::BruteForceCutOracle::compute<double>(inst.graph, inst.weights);
            const double bf_tol =
                1e-7 * std::max({1.0, std::abs(res.min_cut_weight), std::abs(bf_w)});
            ASSERT_NEAR(res.min_cut_weight, bf_w, bf_tol)
                << "Float brute-force mismatch on trial " << trial;
        }
    }
}

#if !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
TEST(GlobalMinCutTest, ZeroReallocationDuringVertexContractionPhases) {
    auto build_barbell = [](std::size_t half_n) {
        std::vector<std::tuple<VertexId, VertexId, double>> edges;
        for (std::size_t u = 0; u < half_n; ++u) {
            for (std::size_t v = u + 1U; v < half_n; ++v) {
                edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v), 50.0);
                edges.emplace_back(static_cast<VertexId>(u + half_n),
                                   static_cast<VertexId>(v + half_n), 50.0);
            }
        }
        edges.emplace_back(0U, static_cast<VertexId>(half_n), 1.5);
        edges.emplace_back(static_cast<VertexId>(half_n - 1U),
                           static_cast<VertexId>(2U * half_n - 1U), 2.5);
        return algoat::graph::test::build_weighted_csr<double>(2U * half_n, edges);
    };

    // Floating-point runs all (V - 1) contraction phases without NOI early-skipping.
    const auto small_inst = build_barbell(6U);  // V = 12 (11 contraction phases)
    const auto large_inst = build_barbell(40U); // V = 80 (79 contraction phases)

    std::size_t allocs_small = 0U;
    {
        ScopedAllocCounter tracker;
        const auto res = global_min_cut<double>(small_inst.graph, small_inst.weights);
        tracker.stop();
        allocs_small = tracker.count();
        EXPECT_DOUBLE_EQ(res.min_cut_weight, 4.0);
    }

    std::size_t allocs_large = 0U;
    {
        ScopedAllocCounter tracker;
        const auto res = global_min_cut<double>(large_inst.graph, large_inst.weights);
        tracker.stop();
        allocs_large = tracker.count();
        EXPECT_DOUBLE_EQ(res.min_cut_weight, 4.0);
    }

    // Allocation count must be strictly constant O(1) independent of V and contraction phase count.
    EXPECT_GT(allocs_small, 0U);
    EXPECT_EQ(allocs_small, allocs_large);
}
#endif

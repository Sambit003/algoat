#include "algoat/graph/community.hpp"
#include "community_test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace algoat::graph {
namespace {

TEST(CommunityDetectionTest, RejectsDirectedGraph) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}, {2, 0}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, /*directed=*/true);

    EXPECT_THROW((void)detect_communities(g, CommunityMethod::Leiden), std::invalid_argument);
    EXPECT_THROW((void)detect_communities(g, CommunityMethod::Louvain), std::invalid_argument);
    EXPECT_THROW((void)leiden_community(g), std::invalid_argument);
    EXPECT_THROW((void)louvain_community(g), std::invalid_argument);
}

TEST(CommunityDetectionTest, RejectsInvalidResolution) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}};
    const auto g = CSRGraph<void>::build_from_edges(2, edges, false);

    EXPECT_THROW((void)detect_communities(g, CommunityMethod::Leiden, -0.5), std::invalid_argument);
    EXPECT_THROW((void)detect_communities(g, CommunityMethod::Louvain,
                                          std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
    EXPECT_THROW((void)detect_communities(g, CommunityMethod::Leiden,
                                          std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST(CommunityDetectionTest, RejectsNegativeOrNonFiniteWeights) {
    const std::vector<std::tuple<VertexId, VertexId, double>> neg_edges = {{0, 1, -1.0}};
    const auto g_neg = CSRGraph<double>::build_from_weighted_edges(2, neg_edges, false);
    EXPECT_THROW((void)detect_communities(g_neg, CommunityMethod::Leiden), std::invalid_argument);

    const std::vector<std::tuple<VertexId, VertexId, double>> nan_edges = {
        {0, 1, std::numeric_limits<double>::quiet_NaN()}};
    const auto g_nan = CSRGraph<double>::build_from_weighted_edges(2, nan_edges, false);
    EXPECT_THROW((void)detect_communities(g_nan, CommunityMethod::Louvain), std::invalid_argument);
}

TEST(CommunityDetectionTest, HandlesEmptySingleAndEdgelessGraphs) {
    const auto empty = CSRGraph<void>::build_from_edges(0, {}, false);
    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(empty, method);
        EXPECT_TRUE(res.node_to_community.empty());
        EXPECT_EQ(res.num_communities, 0U);
        EXPECT_DOUBLE_EQ(res.modularity, 0.0);
    }

    const auto single = CSRGraph<void>::build_from_edges(1, {}, false);
    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(single, method);
        ASSERT_EQ(res.node_to_community.size(), 1U);
        EXPECT_EQ(res.node_to_community[0], 0U);
        EXPECT_EQ(res.num_communities, 1U);
        EXPECT_DOUBLE_EQ(res.modularity, 0.0);
    }

    const auto edgeless = CSRGraph<void>::build_from_edges(5, {}, false);
    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(edgeless, method);
        EXPECT_TRUE(test_utils::is_valid_canonical_partition(res.node_to_community, 5,
                                                             res.num_communities));
        EXPECT_EQ(res.num_communities, 5U);
        EXPECT_DOUBLE_EQ(res.modularity, 0.0);
    }
}

TEST(CommunityDetectionTest, ZeroIterationsReturnsSingletonPartitionWithExactModularity) {
    const std::vector<std::pair<VertexId, VertexId>> edges = {{0, 1}, {1, 2}, {2, 0}};
    const auto g = CSRGraph<void>::build_from_edges(3, edges, false);
    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(g, method, 1.0, /*max_iterations=*/0);
        EXPECT_EQ(res.num_communities, 3U);
        EXPECT_TRUE(test_utils::is_valid_canonical_partition(res.node_to_community, 3,
                                                             res.num_communities));
        const double expected_q = test_utils::reference_modularity(g, res.node_to_community, 1.0);
        EXPECT_NEAR(res.modularity, expected_q, 1e-12);
    }
}

TEST(CommunityDetectionTest, RecoversDisjointCliquesWithExactModularity) {
    constexpr std::size_t kCliques = 4;
    constexpr std::size_t kSize = 5;
    std::vector<std::pair<VertexId, VertexId>> edges;
    for (std::size_t c = 0; c < kCliques; ++c) {
        const std::size_t base = c * kSize;
        for (std::size_t i = 0; i < kSize; ++i) {
            for (std::size_t j = i + 1; j < kSize; ++j) {
                edges.emplace_back(static_cast<VertexId>(base + i),
                                   static_cast<VertexId>(base + j));
            }
        }
    }
    const auto g = CSRGraph<void>::build_from_edges(kCliques * kSize, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(g, method);
        EXPECT_EQ(res.num_communities, kCliques);
        EXPECT_TRUE(test_utils::is_valid_canonical_partition(
            res.node_to_community, kCliques * kSize, res.num_communities));
        // k equal disjoint cliques have exact modularity 1 - 1/k = 0.75
        EXPECT_NEAR(res.modularity, 0.75, 1e-12);
        EXPECT_NEAR(res.modularity, test_utils::reference_modularity(g, res.node_to_community, 1.0),
                    1e-12);
        for (std::size_t c = 0; c < kCliques; ++c) {
            const std::size_t expected_comm = res.node_to_community[c * kSize];
            for (std::size_t i = 1; i < kSize; ++i) {
                EXPECT_EQ(res.node_to_community[c * kSize + i], expected_comm);
            }
        }
        EXPECT_EQ(test_utils::count_disconnected_communities(g, res.node_to_community,
                                                             res.num_communities),
                  0U);
    }
}

TEST(CommunityDetectionTest, RecoversBarbellGraphTwoCommunities) {
    std::vector<std::pair<VertexId, VertexId>> edges;
    for (VertexId i = 0; i < 6; ++i) {
        for (VertexId j = i + 1; j < 6; ++j) {
            edges.emplace_back(i, j);
            edges.emplace_back(static_cast<VertexId>(i + 6), static_cast<VertexId>(j + 6));
        }
    }
    edges.emplace_back(5, 6); // single bridge
    const auto g = CSRGraph<void>::build_from_edges(12, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(g, method);
        EXPECT_EQ(res.num_communities, 2U);
        const std::size_t c0 = res.node_to_community[0];
        const std::size_t c1 = res.node_to_community[6];
        EXPECT_NE(c0, c1);
        for (std::size_t u = 0; u < 6; ++u) {
            EXPECT_EQ(res.node_to_community[u], c0);
            EXPECT_EQ(res.node_to_community[u + 6], c1);
        }
        EXPECT_NEAR(res.modularity, test_utils::reference_modularity(g, res.node_to_community, 1.0),
                    1e-12);
    }
}

TEST(CommunityDetectionTest, CompleteGraphFormsSingleCommunityWithZeroModularity) {
    std::vector<std::pair<VertexId, VertexId>> edges;
    for (VertexId i = 0; i < 8; ++i) {
        for (VertexId j = i + 1; j < 8; ++j) {
            edges.emplace_back(i, j);
        }
    }
    const auto g = CSRGraph<void>::build_from_edges(8, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(g, method);
        EXPECT_EQ(res.num_communities, 1U);
        EXPECT_NEAR(res.modularity, 0.0, 1e-12);
    }
}

TEST(CommunityDetectionTest, WeightedGraphRespectsEdgeWeightsAndTypes) {
    // Ring of 6 vertices with heavy edges inside {0,1,2} and {3,4,5}, light edges between them.
    const std::vector<std::tuple<VertexId, VertexId, double>> edges_d = {
        {0, 1, 20.0}, {1, 2, 20.0}, {2, 0, 20.0}, {3, 4, 20.0},
        {4, 5, 20.0}, {5, 3, 20.0}, {2, 3, 0.5},  {5, 0, 0.5}};
    const auto gd = CSRGraph<double>::build_from_weighted_edges(6, edges_d, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(gd, method);
        EXPECT_EQ(res.num_communities, 2U);
        EXPECT_EQ(res.node_to_community[0], res.node_to_community[1]);
        EXPECT_EQ(res.node_to_community[1], res.node_to_community[2]);
        EXPECT_EQ(res.node_to_community[3], res.node_to_community[4]);
        EXPECT_EQ(res.node_to_community[4], res.node_to_community[5]);
        EXPECT_NE(res.node_to_community[0], res.node_to_community[3]);
        EXPECT_NEAR(res.modularity,
                    test_utils::reference_modularity(gd, res.node_to_community, 1.0), 1e-12);
    }

    const std::vector<std::tuple<VertexId, VertexId, int64_t>> edges_i = {
        {0, 1, 100}, {1, 2, 100}, {2, 0, 100}, {3, 4, 100}, {4, 5, 100}, {5, 3, 100}, {2, 3, 1}};
    const auto gi = CSRGraph<int64_t>::build_from_weighted_edges(6, edges_i, false);
    const auto res_i = leiden_community(gi);
    EXPECT_EQ(res_i.num_communities, 2U);
    EXPECT_NEAR(res_i.modularity,
                test_utils::reference_modularity(gi, res_i.node_to_community, 1.0), 1e-12);
}

TEST(CommunityDetectionTest, HandlesSelfLoopsAndIsolatedVertices) {
    // Two triangles {0,1,2} and {3,4,5} with self-loops, plus isolated vertices 6 and 7.
    const std::vector<std::tuple<VertexId, VertexId, double>> edges = {
        {0, 0, 2.0}, {0, 1, 1.0}, {1, 2, 1.0}, {2, 0, 1.0},
        {3, 3, 3.0}, {3, 4, 1.0}, {4, 5, 1.0}, {5, 3, 1.0}};
    const auto g = CSRGraph<double>::build_from_weighted_edges(8, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto res = detect_communities(g, method);
        EXPECT_EQ(res.num_communities, 4U);
        EXPECT_EQ(res.node_to_community[0], res.node_to_community[1]);
        EXPECT_EQ(res.node_to_community[1], res.node_to_community[2]);
        EXPECT_EQ(res.node_to_community[3], res.node_to_community[4]);
        EXPECT_EQ(res.node_to_community[4], res.node_to_community[5]);
        EXPECT_NE(res.node_to_community[6], res.node_to_community[7]);
        EXPECT_NE(res.node_to_community[6], res.node_to_community[0]);
        EXPECT_NE(res.node_to_community[6], res.node_to_community[3]);
        EXPECT_NEAR(res.modularity, test_utils::reference_modularity(g, res.node_to_community, 1.0),
                    1e-12);
        EXPECT_EQ(test_utils::count_disconnected_communities(g, res.node_to_community,
                                                             res.num_communities),
                  0U);
    }
}

TEST(CommunityDetectionTest, ResolutionParameterControlsGranularity) {
    // Two K_5 cliques joined by a single bridge.
    std::vector<std::pair<VertexId, VertexId>> edges;
    for (VertexId i = 0; i < 5; ++i) {
        for (VertexId j = i + 1; j < 5; ++j) {
            edges.emplace_back(i, j);
            edges.emplace_back(static_cast<VertexId>(i + 5), static_cast<VertexId>(j + 5));
        }
    }
    edges.emplace_back(4, 5);
    const auto g = CSRGraph<void>::build_from_edges(10, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto coarse = detect_communities(g, method, /*resolution=*/0.0);
        const auto standard = detect_communities(g, method, /*resolution=*/1.0);
        const auto fine = detect_communities(g, method, /*resolution=*/25.0);

        EXPECT_EQ(coarse.num_communities, 1U);
        EXPECT_EQ(standard.num_communities, 2U);
        EXPECT_GE(fine.num_communities, 8U);
        EXPECT_NEAR(coarse.modularity,
                    test_utils::reference_modularity(g, coarse.node_to_community, 0.0), 1e-12);
        EXPECT_NEAR(fine.modularity,
                    test_utils::reference_modularity(g, fine.node_to_community, 25.0), 1e-12);
    }
}

TEST(CommunityDetectionTest, ZacharyKarateClubMatchesOrExceedsNetworkXBenchmark) {
    const auto karate = test_utils::build_zachary_karate_club();
    ASSERT_EQ(karate.num_vertices(), 34U);
    ASSERT_EQ(karate.num_edges(), 156U); // 78 undirected edges stored symmetrically

    const auto louvain = louvain_community(karate);
    const auto leiden = leiden_community(karate);

    EXPECT_TRUE(test_utils::is_valid_canonical_partition(louvain.node_to_community, 34,
                                                         louvain.num_communities));
    EXPECT_TRUE(test_utils::is_valid_canonical_partition(leiden.node_to_community, 34,
                                                         leiden.num_communities));

    // Exact global optimum for unweighted Karate Club is Q ~= 0.41979 (4 communities);
    // NetworkX louvain_communities achieves ~0.415 - 0.4198.
    EXPECT_GE(louvain.modularity, 0.415);
    EXPECT_GE(leiden.modularity, 0.415);
    EXPECT_NEAR(louvain.modularity,
                test_utils::reference_modularity(karate, louvain.node_to_community, 1.0), 1e-12);
    EXPECT_NEAR(leiden.modularity,
                test_utils::reference_modularity(karate, leiden.node_to_community, 1.0), 1e-12);
    EXPECT_EQ(test_utils::count_disconnected_communities(karate, leiden.node_to_community,
                                                         leiden.num_communities),
              0U);
}

TEST(CommunityDetectionTest, PlantedPartitionLFRBenchmarksAndZeroDisconnectedLeiden) {
    // 8 communities x 20 nodes = 160 nodes, testing increasing inter-community mixing.
    struct Case {
        double p_in;
        double p_out;
        double min_nmi;
    };
    const std::vector<Case> cases = {
        {0.50, 0.01, 0.95},
        {0.45, 0.02, 0.90},
        {0.40, 0.04, 0.75},
        {0.30, 0.06, 0.40},
    };

    for (std::size_t idx = 0; idx < cases.size(); ++idx) {
        const auto planted = test_utils::generate_planted_partition(
            8, 20, cases[idx].p_in, cases[idx].p_out, 0xCAFE0001ULL + idx);
        const double truth_q =
            test_utils::reference_modularity(planted.graph, planted.ground_truth, 1.0);

        const auto louvain = detect_communities(planted.graph, CommunityMethod::Louvain);
        const auto leiden = detect_communities(planted.graph, CommunityMethod::Leiden);

        EXPECT_GE(leiden.modularity, truth_q - 0.02);
        EXPECT_GE(louvain.modularity, truth_q - 0.02);
        EXPECT_GE(test_utils::compute_nmi(leiden.node_to_community, planted.ground_truth),
                  cases[idx].min_nmi);
        EXPECT_NEAR(leiden.modularity,
                    test_utils::reference_modularity(planted.graph, leiden.node_to_community, 1.0),
                    1e-12);
        EXPECT_EQ(test_utils::count_disconnected_communities(
                      planted.graph, leiden.node_to_community, leiden.num_communities),
                  0U);
    }
}

TEST(CommunityDetectionTest, LeidenGuaranteesZeroDisconnectedCommunitiesAcrossStressSuite) {
    std::mt19937_64 rng(0xBADC0FFEE1234567ULL);
    const std::vector<double> resolutions = {0.0, 0.5, 1.0, 1.5, 2.5};

    // 1. Bridge-node stress topology (Traag et al. 2019 counter-example shape):
    // Multiple pairs of cliques connected via shared bridge hubs that also link to a central core.
    {
        std::vector<std::pair<VertexId, VertexId>> edges;
        // Core clique [0..7]
        for (VertexId i = 0; i < 8; ++i) {
            for (VertexId j = i + 1; j < 8; ++j) {
                edges.emplace_back(i, j);
            }
        }
        // 4 bridge nodes [8..11], each bridging two 4-cliques and linked to the core
        VertexId next_v = 12;
        for (VertexId b = 8; b < 12; ++b) {
            for (VertexId c = 0; c < 4; ++c) {
                edges.emplace_back(b, c);
            }
            for (int side = 0; side < 2; ++side) {
                const VertexId base = next_v;
                next_v += 4;
                for (VertexId i = 0; i < 4; ++i) {
                    edges.emplace_back(b, static_cast<VertexId>(base + i));
                    for (VertexId j = i + 1; j < 4; ++j) {
                        edges.emplace_back(static_cast<VertexId>(base + i),
                                           static_cast<VertexId>(base + j));
                    }
                }
            }
        }
        const auto bridge_graph = CSRGraph<void>::build_from_edges(next_v, edges, false);
        for (double gamma : resolutions) {
            const auto res = leiden_community(bridge_graph, gamma);
            EXPECT_EQ(test_utils::count_disconnected_communities(
                          bridge_graph, res.node_to_community, res.num_communities),
                      0U);
            EXPECT_NEAR(
                res.modularity,
                test_utils::reference_modularity(bridge_graph, res.node_to_community, gamma),
                1e-11);
        }
    }

    // 2. 40 random sparse Erdos-Renyi graphs across resolutions.
    for (std::size_t trial = 0; trial < 40; ++trial) {
        const std::size_t n = 20 + (trial % 35);
        std::uniform_real_distribution<double> p_dist(0.05, 0.25);
        const double p = p_dist(rng);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        std::vector<std::pair<VertexId, VertexId>> edges;
        for (std::size_t u = 0; u < n; ++u) {
            for (std::size_t v = u + 1; v < n; ++v) {
                if (u01(rng) < p) {
                    edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v));
                }
            }
        }
        const auto g = CSRGraph<void>::build_from_edges(n, edges, false);
        const double gamma = resolutions[trial % resolutions.size()];
        const auto res = leiden_community(g, gamma);

        EXPECT_TRUE(test_utils::is_valid_canonical_partition(res.node_to_community, n,
                                                             res.num_communities));
        EXPECT_EQ(test_utils::count_disconnected_communities(g, res.node_to_community,
                                                             res.num_communities),
                  0U);
        EXPECT_NEAR(res.modularity,
                    test_utils::reference_modularity(g, res.node_to_community, gamma), 1e-11);
    }
}

TEST(CommunityDetectionTest, HighDegreeHubExercisesSIMDAndIsDeterministic) {
    // 12 cliques of size 5 + a central hub connected to 1 vertex of every clique (degree 12 > 4).
    constexpr std::size_t kCliques = 12;
    constexpr std::size_t kCliqueSize = 5;
    const std::size_t n = kCliques * kCliqueSize + 1;
    const auto hub = static_cast<VertexId>(n - 1);

    std::vector<std::pair<VertexId, VertexId>> edges;
    for (std::size_t c = 0; c < kCliques; ++c) {
        const std::size_t base = c * kCliqueSize;
        edges.emplace_back(hub, static_cast<VertexId>(base));
        for (std::size_t i = 0; i < kCliqueSize; ++i) {
            for (std::size_t j = i + 1; j < kCliqueSize; ++j) {
                edges.emplace_back(static_cast<VertexId>(base + i),
                                   static_cast<VertexId>(base + j));
            }
        }
    }
    const auto g = CSRGraph<void>::build_from_edges(n, edges, false);

    for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
        const auto r1 = detect_communities(g, method);
        const auto r2 = detect_communities(g, method);
        EXPECT_EQ(r1.num_communities, r2.num_communities);
        EXPECT_EQ(r1.node_to_community, r2.node_to_community);
        EXPECT_DOUBLE_EQ(r1.modularity, r2.modularity);
        EXPECT_EQ(r1.num_communities, kCliques);
        EXPECT_NEAR(r1.modularity, test_utils::reference_modularity(g, r1.node_to_community, 1.0),
                    1e-12);
    }
}

TEST(CommunityDetectionTest, ExtremeWeightScalesAreOverflowAndUnderflowImmune) {
    // Same barbell topology scaled by 1e-200 and 1e+200: modularity and partition must be
    // scale-invariant without NaN/Inf from m*m underflow or overflow.
    for (double scale : {1e-200, 1e200}) {
        std::vector<std::tuple<VertexId, VertexId, double>> edges;
        for (VertexId i = 0; i < 5; ++i) {
            for (VertexId j = i + 1; j < 5; ++j) {
                edges.emplace_back(i, j, scale);
                edges.emplace_back(static_cast<VertexId>(i + 5), static_cast<VertexId>(j + 5),
                                   scale);
            }
        }
        edges.emplace_back(4, 5, scale);
        const auto g = CSRGraph<double>::build_from_weighted_edges(10, edges, false);

        for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
            const auto res = detect_communities(g, method, 1.0);
            EXPECT_TRUE(std::isfinite(res.modularity));
            EXPECT_EQ(res.num_communities, 2U);
            EXPECT_GT(res.modularity, 0.4);
            EXPECT_EQ(test_utils::count_disconnected_communities(g, res.node_to_community,
                                                                 res.num_communities),
                      0U);
        }
    }
}

TEST(CommunityDetectionTest, HeterogeneousLFRStyleCommunitySizesAndDegrees) {
    // Heterogeneous community sizes (8, 12, 18, 25, 37 -> 100 vertices) with hub-heavy
    // preferential-attachment-like intra-community edges and sparse inter-community mixing.
    const std::vector<std::size_t> sizes = {8, 12, 18, 25, 37};
    const std::size_t n = 100;
    std::vector<std::size_t> truth(n, 0);
    std::size_t offset = 0;
    for (std::size_t c = 0; c < sizes.size(); ++c) {
        for (std::size_t i = 0; i < sizes[c]; ++i) {
            truth[offset + i] = c;
        }
        offset += sizes[c];
    }

    std::mt19937_64 rng(0x1F2E3D4C5B6A7988ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<std::pair<VertexId, VertexId>> edges;

    offset = 0;
    for (std::size_t c = 0; c < sizes.size(); ++c) {
        const std::size_t sz = sizes[c];
        // Build skewed degree distribution inside each community (first 2 vertices are hubs).
        for (std::size_t i = 0; i < sz; ++i) {
            for (std::size_t j = i + 1; j < sz; ++j) {
                const double p_intra = (i < 2) ? 0.75 : 0.25;
                if (u01(rng) < p_intra) {
                    edges.emplace_back(static_cast<VertexId>(offset + i),
                                       static_cast<VertexId>(offset + j));
                }
            }
        }
        offset += sz;
    }
    // Sparse inter-community mixing edges.
    for (std::size_t u = 0; u < n; ++u) {
        for (std::size_t v = u + 1; v < n; ++v) {
            if (truth[u] != truth[v] && u01(rng) < 0.012) {
                edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v));
            }
        }
    }

    const auto g = CSRGraph<void>::build_from_edges(n, edges, false);
    const double truth_q = test_utils::reference_modularity(g, truth, 1.0);

    const auto louvain = louvain_community(g);
    const auto leiden = leiden_community(g);

    EXPECT_GE(louvain.modularity, truth_q - 0.02);
    EXPECT_GE(leiden.modularity, truth_q - 0.02);
    EXPECT_GE(test_utils::compute_nmi(leiden.node_to_community, truth), 0.90);
    EXPECT_EQ(test_utils::count_disconnected_communities(g, leiden.node_to_community,
                                                         leiden.num_communities),
              0U);
    EXPECT_NEAR(leiden.modularity,
                test_utils::reference_modularity(g, leiden.node_to_community, 1.0), 1e-12);
}

} // namespace
} // namespace algoat::graph

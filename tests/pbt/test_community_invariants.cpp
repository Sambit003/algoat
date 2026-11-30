#include "../graph/community_test_utils.hpp"
#include "algoat/graph/community.hpp"
#include "algoat/graph/csr_graph.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <tuple>
#include <utility>
#include <vector>

namespace algoat::graph {
namespace {

TEST(CommunityPBT, UnweightedGraphInvariantsAndZeroDisconnectedLeiden) {
    rc::check(
        "Unweighted graphs satisfy canonical partition, exact oracle modularity, bounds, and 0% "
        "disconnected Leiden communities",
        [](std::size_t raw_v, const std::vector<std::pair<uint32_t, uint32_t>>& raw_edges,
           uint8_t raw_gamma) {
            const std::size_t n = raw_v % 40U;
            std::vector<std::pair<VertexId, VertexId>> edges;
            if (n > 0) {
                edges.reserve(raw_edges.size());
                for (const auto& [u, v] : raw_edges) {
                    edges.emplace_back(static_cast<VertexId>(u % n), static_cast<VertexId>(v % n));
                }
            }
            const auto g = CSRGraph<void>::build_from_edges(n, edges, false);
            const double gamma = static_cast<double>(raw_gamma % 50U) * 0.1; // [0.0, 4.9]

            for (auto method : {CommunityMethod::Louvain, CommunityMethod::Leiden}) {
                const auto res = detect_communities(g, method, gamma);
                RC_ASSERT(test_utils::is_valid_canonical_partition(res.node_to_community, n,
                                                                   res.num_communities));
                const double oracle_q =
                    test_utils::reference_modularity(g, res.node_to_community, gamma);
                RC_ASSERT(std::abs(res.modularity - oracle_q) <= 1e-9);

                if (gamma == 1.0 && g.num_edges() > 0) {
                    RC_ASSERT(res.modularity >= -0.5 - 1e-9);
                    RC_ASSERT(res.modularity < 1.0 + 1e-9);
                }

                if (method == CommunityMethod::Leiden) {
                    RC_ASSERT(test_utils::count_disconnected_communities(
                                  g, res.node_to_community, res.num_communities) == 0U);
                }
            }
        });
}

TEST(CommunityPBT, WeightedGraphInvariantsAndDeterminism) {
    rc::check("Weighted graphs satisfy oracle parity, determinism, and 0% disconnected Leiden "
              "communities",
              [](std::size_t raw_v,
                 const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges,
                 uint8_t raw_gamma) {
                  const std::size_t n = raw_v % 35U;
                  std::vector<std::tuple<VertexId, VertexId, double>> edges;
                  if (n > 0) {
                      edges.reserve(raw_edges.size());
                      for (const auto& [u, v, raw_w] : raw_edges) {
                          const double w = static_cast<double>(raw_w % 200U) / 10.0; // includes 0.0
                          edges.emplace_back(static_cast<VertexId>(u % n),
                                             static_cast<VertexId>(v % n), w);
                      }
                  }
                  const auto g = CSRGraph<double>::build_from_weighted_edges(n, edges, false);
                  const double gamma = static_cast<double>(raw_gamma % 40U) * 0.125;

                  const auto leiden1 = leiden_community(g, gamma);
                  const auto leiden2 = leiden_community(g, gamma);
                  RC_ASSERT(leiden1.num_communities == leiden2.num_communities);
                  RC_ASSERT(leiden1.node_to_community == leiden2.node_to_community);
                  RC_ASSERT(leiden1.modularity == leiden2.modularity);

                  RC_ASSERT(test_utils::is_valid_canonical_partition(leiden1.node_to_community, n,
                                                                     leiden1.num_communities));
                  RC_ASSERT(test_utils::count_disconnected_communities(
                                g, leiden1.node_to_community, leiden1.num_communities) == 0U);
                  const double oracle_leiden =
                      test_utils::reference_modularity(g, leiden1.node_to_community, gamma);
                  RC_ASSERT(std::abs(leiden1.modularity - oracle_leiden) <= 1e-8);

                  const auto louvain = louvain_community(g, gamma);
                  RC_ASSERT(test_utils::is_valid_canonical_partition(louvain.node_to_community, n,
                                                                     louvain.num_communities));
                  const double oracle_louvain =
                      test_utils::reference_modularity(g, louvain.node_to_community, gamma);
                  RC_ASSERT(std::abs(louvain.modularity - oracle_louvain) <= 1e-8);
              });
}

} // namespace
} // namespace algoat::graph

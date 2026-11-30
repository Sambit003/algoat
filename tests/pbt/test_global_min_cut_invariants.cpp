#include "../graph/global_min_cut_test_utils.hpp"
#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/global_min_cut.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using algoat::graph::CSRGraph;
using algoat::graph::global_min_cut;
using algoat::graph::GlobalMinCutResult;
using algoat::graph::VertexId;
using algoat::graph::test::BGLStyleStoerWagnerOracle;
using algoat::graph::test::BruteForceCutOracle;
using algoat::graph::test::build_weighted_csr;
using algoat::graph::test::LemonStyleNagamochiIbarakiOracle;
using algoat::graph::test::MaxFlowMinCutOracle;
using algoat::graph::test::verify_cut_invariants;

namespace {

std::vector<std::tuple<VertexId, VertexId, int64_t>>
normalize_weighted_edges(std::size_t num_v,
                         const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges) {
    std::vector<std::tuple<VertexId, VertexId, int64_t>> edges;
    edges.reserve(raw_edges.size());
    for (const auto& [u, v, raw_w] : raw_edges) {
        const VertexId uu = static_cast<VertexId>(u % num_v);
        const VertexId vv = static_cast<VertexId>(v % num_v);
        const int64_t w = static_cast<int64_t>(raw_w % 200U); // includes 0-weight edges
        edges.emplace_back(uu, vv, w);
    }
    return edges;
}

} // namespace

TEST(GlobalMinCutPBT, ExactParityWithBruteForceMaxFlowBGLAndLemonOracles) {
    rc::check("global_min_cut matches brute-force, Dinic max-flow, BGL, and LEMON for V in [2, 11]",
              [](std::size_t raw_v,
                 const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges) {
                  const std::size_t num_v = 2U + (raw_v % 10U);
                  const auto edges = normalize_weighted_edges(num_v, raw_edges);
                  const auto inst = build_weighted_csr<int64_t>(num_v, edges);

                  const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
                  RC_ASSERT(verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
                  RC_ASSERT(res.min_cut_weight ==
                            BruteForceCutOracle::compute<int64_t>(inst.graph, inst.weights));
                  RC_ASSERT(res.min_cut_weight ==
                            MaxFlowMinCutOracle::compute(inst.graph, inst.weights));
                  RC_ASSERT(res.min_cut_weight ==
                            BGLStyleStoerWagnerOracle::compute<int64_t>(inst.graph, inst.weights));
                  RC_ASSERT(res.min_cut_weight ==
                            LemonStyleNagamochiIbarakiOracle::compute(inst.graph, inst.weights));
              });
}

TEST(GlobalMinCutPBT, StructuralInvariantsAndOracleParityOnLargerGraphs) {
    rc::check("Bipartition invariants and BGL/LEMON parity hold across V in [2, 40]",
              [](std::size_t raw_v,
                 const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges) {
                  const std::size_t num_v = 2U + (raw_v % 39U);
                  const auto edges = normalize_weighted_edges(num_v, raw_edges);
                  const auto inst = build_weighted_csr<int64_t>(num_v, edges);

                  const auto res = global_min_cut<int64_t>(inst.graph, inst.weights);
                  RC_ASSERT(verify_cut_invariants<int64_t>(inst.graph, inst.weights, res));
                  RC_ASSERT(res.min_cut_weight ==
                            BGLStyleStoerWagnerOracle::compute<int64_t>(inst.graph, inst.weights));
                  RC_ASSERT(res.min_cut_weight ==
                            LemonStyleNagamochiIbarakiOracle::compute(inst.graph, inst.weights));
              });
}

TEST(GlobalMinCutPBT, ScalingHomogeneityAndEdgeAdditionMonotonicity) {
    rc::check("Scaling weights by c scales min_cut_weight by c; adding a non-negative edge never "
              "decreases min_cut_weight",
              [](std::size_t raw_v,
                 const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges,
                 uint16_t raw_scale, uint32_t extra_u, uint32_t extra_v, uint16_t extra_w) {
                  const std::size_t num_v = 2U + (raw_v % 24U);
                  const auto edges = normalize_weighted_edges(num_v, raw_edges);
                  const auto inst = build_weighted_csr<int64_t>(num_v, edges);

                  const auto base_res = global_min_cut<int64_t>(inst.graph, inst.weights);
                  RC_ASSERT(verify_cut_invariants<int64_t>(inst.graph, inst.weights, base_res));

                  const int64_t scale = 1 + static_cast<int64_t>(raw_scale % 100U);
                  std::vector<int64_t> scaled_weights(inst.weights.size());
                  for (std::size_t i = 0; i < inst.weights.size(); ++i) {
                      scaled_weights[i] = inst.weights[i] * scale;
                  }
                  const auto scaled_res = global_min_cut<int64_t>(inst.graph, scaled_weights);
                  RC_ASSERT(scaled_res.min_cut_weight == base_res.min_cut_weight * scale);

                  auto augmented_edges = edges;
                  const int64_t added_w = static_cast<int64_t>(extra_w % 200U);
                  augmented_edges.emplace_back(static_cast<VertexId>(extra_u % num_v),
                                               static_cast<VertexId>(extra_v % num_v), added_w);
                  const auto aug_inst = build_weighted_csr<int64_t>(num_v, augmented_edges);
                  const auto aug_res = global_min_cut<int64_t>(aug_inst.graph, aug_inst.weights);
                  RC_ASSERT(aug_res.min_cut_weight >= base_res.min_cut_weight);
                  RC_ASSERT(aug_res.min_cut_weight <= base_res.min_cut_weight + added_w);
              });
}

TEST(GlobalMinCutPBT, FloatingPointParityWithBGLOracle) {
    rc::check("Floating-point global_min_cut matches BGL-style Stoer-Wagner oracle",
              [](std::size_t raw_v,
                 const std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>& raw_edges) {
                  const std::size_t num_v = 2U + (raw_v % 24U);
                  std::vector<std::tuple<VertexId, VertexId, double>> edges;
                  edges.reserve(raw_edges.size());
                  for (const auto& [u, v, raw_w] : raw_edges) {
                      edges.emplace_back(static_cast<VertexId>(u % num_v),
                                         static_cast<VertexId>(v % num_v),
                                         static_cast<double>(raw_w % 256U) / 16.0);
                  }
                  const auto inst = build_weighted_csr<double>(num_v, edges);

                  const auto res = global_min_cut<double>(inst.graph, inst.weights);
                  RC_ASSERT(verify_cut_invariants<double>(inst.graph, inst.weights, res, 1e-9));

                  const double bgl_w =
                      BGLStyleStoerWagnerOracle::compute<double>(inst.graph, inst.weights);
                  const double tol =
                      1e-9 * std::max({1.0, std::abs(res.min_cut_weight), std::abs(bgl_w)});
                  RC_ASSERT(std::abs(res.min_cut_weight - bgl_w) <= tol);
              });
}

TEST(GlobalMinCutPBT, RejectsDirectedAndUndersizedGraphs) {
    rc::check("Directed graphs and graphs with V < 2 always throw std::invalid_argument",
              [](std::size_t raw_v, const std::vector<std::pair<uint32_t, uint32_t>>& raw_edges,
                 bool directed_small) {
                  const std::size_t small_v = raw_v % 2U; // 0 or 1
                  std::vector<std::pair<VertexId, VertexId>> small_edges;
                  if (small_v == 1U && !raw_edges.empty()) {
                      small_edges.emplace_back(0U, 0U);
                  }
                  const auto small_g =
                      CSRGraph<void>::build_from_edges(small_v, small_edges, directed_small);
                  const std::vector<int64_t> small_w(small_g.num_edges(), 1);
                  RC_ASSERT_THROWS_AS(static_cast<void>(global_min_cut<int64_t>(small_g, small_w)),
                                      std::invalid_argument);

                  const std::size_t num_v = 2U + (raw_v % 20U);
                  std::vector<std::pair<VertexId, VertexId>> edges;
                  edges.reserve(raw_edges.size());
                  for (const auto& [u, v] : raw_edges) {
                      edges.emplace_back(static_cast<VertexId>(u % num_v),
                                         static_cast<VertexId>(v % num_v));
                  }
                  const auto dg = CSRGraph<void>::build_from_edges(num_v, edges, /*directed=*/true);
                  const std::vector<int64_t> weights(dg.num_edges(), 1);
                  RC_ASSERT_THROWS_AS(static_cast<void>(global_min_cut<int64_t>(dg, weights)),
                                      std::invalid_argument);
              });
}

#include "../graph/global_min_cut_test_utils.hpp"
#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/global_min_cut.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

using algoat::graph::CSRGraph;
using algoat::graph::global_min_cut;
using algoat::graph::VertexId;
using algoat::graph::test::BGLStyleStoerWagnerOracle;
using algoat::graph::test::BruteForceCutOracle;
using algoat::graph::test::build_weighted_csr;
using algoat::graph::test::LemonStyleNagamochiIbarakiOracle;
using algoat::graph::test::MaxFlowMinCutOracle;
using algoat::graph::test::verify_cut_invariants;

namespace {

inline void fuzz_require(bool condition) noexcept {
    if (!condition) {
        std::abort();
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size == 0U) {
        return 0;
    }

    const std::size_t num_v = 2U + (static_cast<std::size_t>(data[0]) % 39U); // [2, 40]
    const std::size_t remaining = size - 1U;
    const std::size_t num_edges = std::min<std::size_t>(remaining / 4U, 200U);

    std::vector<std::tuple<VertexId, VertexId, int64_t>> i64_edges;
    std::vector<std::tuple<VertexId, VertexId, double>> f64_edges;
    i64_edges.reserve(num_edges);
    f64_edges.reserve(num_edges);

    for (std::size_t i = 0; i < num_edges; ++i) {
        const std::size_t off = 1U + i * 4U;
        const VertexId u = static_cast<VertexId>(data[off] % num_v);
        const VertexId v = static_cast<VertexId>(data[off + 1U] % num_v);
        uint16_t raw_w = 0;
        std::memcpy(&raw_w, data + off + 2U, sizeof(uint16_t));
        const int64_t w = static_cast<int64_t>(raw_w % 512U);
        i64_edges.emplace_back(u, v, w);
        f64_edges.emplace_back(u, v, static_cast<double>(w) / 16.0);
    }

    const auto i64_inst = build_weighted_csr<int64_t>(num_v, i64_edges);
    const auto i64_res = global_min_cut<int64_t>(i64_inst.graph, i64_inst.weights);

    fuzz_require(verify_cut_invariants<int64_t>(i64_inst.graph, i64_inst.weights, i64_res));
    fuzz_require(i64_res.min_cut_weight ==
                 BGLStyleStoerWagnerOracle::compute<int64_t>(i64_inst.graph, i64_inst.weights));
    fuzz_require(i64_res.min_cut_weight ==
                 LemonStyleNagamochiIbarakiOracle::compute(i64_inst.graph, i64_inst.weights));

    if (num_v <= 11U) {
        fuzz_require(i64_res.min_cut_weight ==
                     BruteForceCutOracle::compute<int64_t>(i64_inst.graph, i64_inst.weights));
        fuzz_require(i64_res.min_cut_weight ==
                     MaxFlowMinCutOracle::compute(i64_inst.graph, i64_inst.weights));
    }

    const auto f64_inst = build_weighted_csr<double>(num_v, f64_edges);
    const auto f64_res = global_min_cut<double>(f64_inst.graph, f64_inst.weights);
    fuzz_require(verify_cut_invariants<double>(f64_inst.graph, f64_inst.weights, f64_res, 1e-8));
    const double expected_f64 = static_cast<double>(i64_res.min_cut_weight) / 16.0;
    const double tol =
        1e-8 * std::max({1.0, std::abs(expected_f64), std::abs(f64_res.min_cut_weight)});
    fuzz_require(std::abs(f64_res.min_cut_weight - expected_f64) <= tol);

    return 0;
}

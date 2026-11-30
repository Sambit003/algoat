#include "../graph/community_test_utils.hpp"
#include "algoat/graph/community.hpp"
#include "algoat/graph/csr_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

namespace {

inline void fuzz_require(bool condition) noexcept {
    if (!condition) {
        std::abort();
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size < 3U) {
        return 0;
    }

    const std::size_t num_v = static_cast<std::size_t>(data[0]) % 48U;
    const double gamma = static_cast<double>(data[1] % 50U) * 0.1;
    const std::size_t max_iters = static_cast<std::size_t>(data[2] % 8U);

    const std::size_t remaining = size - 3U;
    const std::size_t num_edges = std::min<std::size_t>(remaining / 4U, 256U);

    std::vector<std::pair<algoat::graph::VertexId, algoat::graph::VertexId>> unweighted_edges;
    std::vector<std::tuple<algoat::graph::VertexId, algoat::graph::VertexId, double>>
        weighted_edges;

    if (num_v > 0U) {
        unweighted_edges.reserve(num_edges);
        weighted_edges.reserve(num_edges);
        for (std::size_t i = 0; i < num_edges; ++i) {
            const std::size_t off = 3U + i * 4U;
            const auto u = static_cast<algoat::graph::VertexId>(data[off] % num_v);
            const auto v = static_cast<algoat::graph::VertexId>(data[off + 1U] % num_v);
            uint16_t raw_w = 0;
            std::memcpy(&raw_w, data + off + 2U, sizeof(uint16_t));
            const double w = static_cast<double>(raw_w % 256U) / 16.0;
            unweighted_edges.emplace_back(u, v);
            weighted_edges.emplace_back(u, v, w);
        }
    }

    const auto ug = algoat::graph::CSRGraph<void>::build_from_edges(num_v, unweighted_edges, false);
    for (auto method :
         {algoat::graph::CommunityMethod::Louvain, algoat::graph::CommunityMethod::Leiden}) {
        const auto res = algoat::graph::detect_communities(ug, method, gamma, max_iters);
        fuzz_require(algoat::graph::test_utils::is_valid_canonical_partition(
            res.node_to_community, num_v, res.num_communities));
        const double oracle_q =
            algoat::graph::test_utils::reference_modularity(ug, res.node_to_community, gamma);
        fuzz_require(std::abs(res.modularity - oracle_q) <= 1e-8);
        if (method == algoat::graph::CommunityMethod::Leiden) {
            fuzz_require(algoat::graph::test_utils::count_disconnected_communities(
                             ug, res.node_to_community, res.num_communities) == 0U);
        }
    }

    const auto wg =
        algoat::graph::CSRGraph<double>::build_from_weighted_edges(num_v, weighted_edges, false);
    const auto w_leiden = algoat::graph::leiden_community(wg, gamma, max_iters);
    fuzz_require(algoat::graph::test_utils::is_valid_canonical_partition(
        w_leiden.node_to_community, num_v, w_leiden.num_communities));
    fuzz_require(algoat::graph::test_utils::count_disconnected_communities(
                     wg, w_leiden.node_to_community, w_leiden.num_communities) == 0U);
    const double w_oracle =
        algoat::graph::test_utils::reference_modularity(wg, w_leiden.node_to_community, gamma);
    fuzz_require(std::abs(w_leiden.modularity - w_oracle) <= 1e-8);

    return 0;
}

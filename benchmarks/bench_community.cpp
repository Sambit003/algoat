#include "algoat/graph/community.hpp"
#include "algoat/graph/csr_graph.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace {

using algoat::graph::CommunityMethod;
using algoat::graph::CSRGraph;
using algoat::graph::detect_communities;
using algoat::graph::VertexId;

CSRGraph<void> build_planted_partition_graph(std::size_t num_communities, std::size_t comm_size,
                                             double p_in, double p_out, uint64_t seed) {
    const std::size_t n = num_communities * comm_size;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<std::pair<VertexId, VertexId>> edges;

    for (std::size_t u = 0; u < n; ++u) {
        const std::size_t cu = u / comm_size;
        for (std::size_t v = u + 1; v < n; ++v) {
            const double p = (cu == (v / comm_size)) ? p_in : p_out;
            if (dist(rng) < p) {
                edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v));
            }
        }
    }
    return CSRGraph<void>::build_from_edges(n, edges, false);
}

void BM_CommunityPlantedPartition(benchmark::State& state, CommunityMethod method) {
    const auto num_communities = static_cast<std::size_t>(state.range(0));
    constexpr std::size_t kCommSize = 32;
    const auto graph = build_planted_partition_graph(num_communities, kCommSize, 0.35, 0.01, 42);

    double last_q = 0.0;
    std::size_t last_k = 0;
    for (auto _ : state) {
        auto res = detect_communities(graph, method);
        last_q = res.modularity;
        last_k = res.num_communities;
        benchmark::DoNotOptimize(res);
    }

    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(graph.num_edges()));
    state.counters["modularity"] = last_q;
    state.counters["communities"] = static_cast<double>(last_k);
}

void BM_LouvainPlanted(benchmark::State& state) {
    BM_CommunityPlantedPartition(state, CommunityMethod::Louvain);
}

void BM_LeidenPlanted(benchmark::State& state) {
    BM_CommunityPlantedPartition(state, CommunityMethod::Leiden);
}

BENCHMARK(BM_LouvainPlanted)->Arg(8)->Arg(16)->Arg(32)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_LeidenPlanted)->Arg(8)->Arg(16)->Arg(32)->Unit(benchmark::kMillisecond);

} // namespace

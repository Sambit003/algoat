/**
 * @file bench_global_min_cut.cpp
 * @brief Google Benchmark suite for Stoer-Wagner Deterministic Global Minimum Cut across
 * sparse Erdos-Renyi, clustered barbell, and dense graph topologies.
 */

#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/global_min_cut.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

using algoat::graph::CSRGraph;
using algoat::graph::global_min_cut;
using algoat::graph::GlobalMinCutResult;
using algoat::graph::VertexId;

namespace {

template <typename WeightType> struct WeightedGraph {
    CSRGraph<void> graph;
    std::vector<WeightType> weights;
};

template <typename WeightType>
WeightedGraph<WeightType>
build_from_weighted(std::size_t n,
                    const std::vector<std::tuple<VertexId, VertexId, WeightType>>& edges) {
    std::vector<std::pair<VertexId, VertexId>> raw;
    raw.reserve(edges.size());
    for (const auto& [u, v, w] : edges) {
        (void)w;
        raw.emplace_back(u, v);
    }
    WeightedGraph<WeightType> out;
    out.graph = CSRGraph<void>::build_from_edges(n, raw, /*directed=*/false);
    out.weights.assign(static_cast<std::size_t>(out.graph.num_edges()), WeightType{0});
    for (const auto& [u, v, w] : edges) {
        if (auto idx = out.graph.find_out_edge_index(u, v)) {
            out.weights[static_cast<std::size_t>(*idx)] += w;
        }
        if (u != v) {
            if (auto rev = out.graph.find_out_edge_index(v, u)) {
                out.weights[static_cast<std::size_t>(*rev)] += w;
            }
        }
    }
    return out;
}

template <typename WeightType>
WeightedGraph<WeightType> make_sparse_random(std::size_t n, std::size_t avg_deg, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::tuple<VertexId, VertexId, WeightType>> edges;
    const std::size_t m = (n * avg_deg) / 2U;
    edges.reserve(m + n);
    for (std::size_t v = 1U; v < n; ++v) {
        edges.emplace_back(static_cast<VertexId>(rng() % v), static_cast<VertexId>(v),
                           static_cast<WeightType>((rng() % 50U) + 1U));
    }
    for (std::size_t i = 0; i < m; ++i) {
        const VertexId u = static_cast<VertexId>(rng() % n);
        const VertexId v = static_cast<VertexId>(rng() % n);
        if (u != v) {
            edges.emplace_back(u, v, static_cast<WeightType>((rng() % 100U) + 1U));
        }
    }
    return build_from_weighted<WeightType>(n, edges);
}

template <typename WeightType>
WeightedGraph<WeightType> make_clustered_barbell(std::size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const std::size_t half = n / 2U;
    std::vector<std::tuple<VertexId, VertexId, WeightType>> edges;
    for (std::size_t u = 0; u < half; ++u) {
        for (std::size_t k = 1U; k <= 8U && u + k < half; ++k) {
            edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(u + k),
                               static_cast<WeightType>(100 + (rng() % 50U)));
        }
    }
    for (std::size_t u = half; u < n; ++u) {
        for (std::size_t k = 1U; k <= 8U && u + k < n; ++k) {
            edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(u + k),
                               static_cast<WeightType>(100 + (rng() % 50U)));
        }
    }
    edges.emplace_back(0U, static_cast<VertexId>(half), static_cast<WeightType>(3));
    edges.emplace_back(static_cast<VertexId>(half - 1U), static_cast<VertexId>(n - 1U),
                       static_cast<WeightType>(4));
    return build_from_weighted<WeightType>(n, edges);
}

void BM_GlobalMinCut_SparseInt64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto wg = make_sparse_random<int64_t>(n, 8U, 42U);
    for (auto _ : state) {
        GlobalMinCutResult<int64_t> res = global_min_cut<int64_t>(wg.graph, wg.weights);
        benchmark::DoNotOptimize(res);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(wg.graph.num_edges() / 2U));
}
BENCHMARK(BM_GlobalMinCut_SparseInt64)
    ->Arg(128)
    ->Arg(512)
    ->Arg(2048)
    ->Unit(benchmark::kMillisecond);

void BM_GlobalMinCut_ClusteredBarbellInt64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto wg = make_clustered_barbell<int64_t>(n, 1337U);
    for (auto _ : state) {
        GlobalMinCutResult<int64_t> res = global_min_cut<int64_t>(wg.graph, wg.weights);
        benchmark::DoNotOptimize(res);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(wg.graph.num_edges() / 2U));
}
BENCHMARK(BM_GlobalMinCut_ClusteredBarbellInt64)
    ->Arg(128)
    ->Arg(512)
    ->Arg(2048)
    ->Unit(benchmark::kMillisecond);

void BM_GlobalMinCut_SparseDouble(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto wg = make_sparse_random<double>(n, 8U, 99U);
    for (auto _ : state) {
        GlobalMinCutResult<double> res = global_min_cut<double>(wg.graph, wg.weights);
        benchmark::DoNotOptimize(res);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(wg.graph.num_edges() / 2U));
}
BENCHMARK(BM_GlobalMinCut_SparseDouble)->Arg(64)->Arg(256)->Arg(512)->Unit(benchmark::kMillisecond);

} // namespace

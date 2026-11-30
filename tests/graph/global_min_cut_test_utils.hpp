/**
 * @file global_min_cut_test_utils.hpp
 * @brief Helpers, independent cut invariant verifiers, random graph generators, and independent
 * reference oracles (BruteForce, Dinic Max-Flow Min-Cut, BGL-equivalent Stoer-Wagner, and
 * LEMON-equivalent Nagamochi-Ibaraki) for testing algoat::graph::global_min_cut.
 */

#pragma once

#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/global_min_cut.hpp"
#include "algoat/graph/max_flow.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace algoat::graph::test {

template <typename WeightType> struct WeightedCSRInstance {
    CSRGraph<void> graph;
    std::vector<WeightType> weights;
};

/**
 * @brief Builds an undirected CSRGraph<void> and matching CSR edge_weights vector from an
 * undirected weighted edge list. Parallel edges between the same endpoints are summed.
 */
template <typename WeightType>
[[nodiscard]] inline WeightedCSRInstance<WeightType>
build_weighted_csr(std::size_t num_vertices,
                   std::span<const std::tuple<VertexId, VertexId, WeightType>> edges) {
    std::vector<std::pair<VertexId, VertexId>> raw_edges;
    raw_edges.reserve(edges.size());
    for (const auto& [u, v, w] : edges) {
        (void)w;
        raw_edges.emplace_back(u, v);
    }

    WeightedCSRInstance<WeightType> inst;
    inst.graph = CSRGraph<void>::build_from_edges(num_vertices, raw_edges, /*directed=*/false);
    inst.weights.assign(static_cast<std::size_t>(inst.graph.num_edges()), WeightType{0});

    for (const auto& [u, v, w] : edges) {
        if (u >= num_vertices || v >= num_vertices) {
            continue;
        }
        if (auto idx = inst.graph.find_out_edge_index(u, v)) {
            inst.weights[static_cast<std::size_t>(*idx)] += w;
        }
        if (u != v) {
            if (auto rev_idx = inst.graph.find_out_edge_index(v, u)) {
                inst.weights[static_cast<std::size_t>(*rev_idx)] += w;
            }
        }
    }
    return inst;
}

/**
 * @brief Computes the exact undirected cut weight directly from the original CSR graph and
 * weight span for a given bipartition (S, T). Self-loops never cross a cut.
 */
template <typename WeightType, typename GraphWeightType>
[[nodiscard]] inline WeightType compute_cut_weight(const CSRGraph<GraphWeightType>& graph,
                                                   std::span<const WeightType> edge_weights,
                                                   const std::vector<std::size_t>& partition_s) {
    const std::size_t num_v = static_cast<std::size_t>(graph.num_vertices());
    std::vector<uint8_t> in_s(num_v, 0U);
    for (const std::size_t v : partition_s) {
        if (v < num_v) {
            in_s[v] = 1U;
        }
    }

    WeightType cut{0};
    const EdgeIndex* row_ptr = graph.row_ptr_data();
    const VertexId* col_idx = graph.col_idx_data();
    for (std::size_t u = 0; u < num_v; ++u) {
        if (in_s[u] == 0U) {
            continue;
        }
        for (EdgeIndex e = row_ptr[u]; e < row_ptr[u + 1U]; ++e) {
            const VertexId v = col_idx[e];
            if (in_s[static_cast<std::size_t>(v)] == 0U) {
                cut += edge_weights[static_cast<std::size_t>(e)];
            }
        }
    }
    return cut;
}

/**
 * @brief Verifies all structural and weight-consistency invariants of GlobalMinCutResult.
 */
template <typename WeightType, typename GraphWeightType>
[[nodiscard]] inline bool verify_cut_invariants(const CSRGraph<GraphWeightType>& graph,
                                                std::span<const WeightType> edge_weights,
                                                const GlobalMinCutResult<WeightType>& res,
                                                double rel_tol = 1e-9) {
    const std::size_t num_v = static_cast<std::size_t>(graph.num_vertices());
    if (res.partition_s.empty() || res.partition_t.empty()) {
        return false;
    }
    if (res.partition_s.size() + res.partition_t.size() != num_v) {
        return false;
    }
    if (!std::is_sorted(res.partition_s.begin(), res.partition_s.end()) ||
        !std::is_sorted(res.partition_t.begin(), res.partition_t.end())) {
        return false;
    }

    std::vector<uint8_t> seen(num_v, 0U);
    for (const std::size_t v : res.partition_s) {
        if (v >= num_v || seen[v] != 0U) {
            return false;
        }
        seen[v] = 1U;
    }
    for (const std::size_t v : res.partition_t) {
        if (v >= num_v || seen[v] != 0U) {
            return false;
        }
        seen[v] = 2U;
    }
    for (const uint8_t tag : seen) {
        if (tag == 0U) {
            return false;
        }
    }

    const WeightType actual = compute_cut_weight(graph, edge_weights, res.partition_s);
    if constexpr (std::floating_point<WeightType>) {
        const double diff =
            std::abs(static_cast<double>(actual) - static_cast<double>(res.min_cut_weight));
        const double scale = std::max({1.0, std::abs(static_cast<double>(actual)),
                                       std::abs(static_cast<double>(res.min_cut_weight))});
        return diff <= rel_tol * scale;
    } else {
        return actual == res.min_cut_weight;
    }
}

/**
 * @struct BruteForceCutOracle
 * @brief Exact definition-based global min-cut oracle enumerating all 2^(V-1) - 1 bipartitions
 * containing vertex 0. Intended for small graphs (V <= 14).
 */
struct BruteForceCutOracle {
    template <typename WeightType>
    [[nodiscard]] static WeightType compute(const CSRGraph<void>& graph,
                                            std::span<const WeightType> edge_weights) {
        const std::size_t n = static_cast<std::size_t>(graph.num_vertices());
        assert(n >= 2U && n <= 64U);
        const EdgeIndex* row_ptr = graph.row_ptr_data();
        const VertexId* col_idx = graph.col_idx_data();

        const uint64_t total_masks = uint64_t{1} << (n - 1U);
        WeightType best = std::numeric_limits<WeightType>::max();

        // Bit 0 is always 1 (vertex 0 in S); iterate non-full masks over remaining V-1 vertices.
        for (uint64_t sub = 0U; sub + 1U < total_masks; ++sub) {
            const uint64_t mask = (sub << 1U) | uint64_t{1};
            WeightType cut{0};
            for (std::size_t u = 0; u < n; ++u) {
                if (((mask >> u) & uint64_t{1}) == 0U) {
                    continue;
                }
                for (EdgeIndex e = row_ptr[u]; e < row_ptr[u + 1U]; ++e) {
                    const std::size_t v = static_cast<std::size_t>(col_idx[e]);
                    if (((mask >> v) & uint64_t{1}) == 0U) {
                        cut += edge_weights[static_cast<std::size_t>(e)];
                    }
                }
            }
            if (cut < best) {
                best = cut;
            }
        }
        return best;
    }
};

/**
 * @struct MaxFlowMinCutOracle
 * @brief Completely independent global min-cut oracle computing min_{t=1..V-1} MaxFlow(0, t)
 * using Dinic's augmenting-path algorithm over symmetric directed capacities.
 */
struct MaxFlowMinCutOracle {
    [[nodiscard]] static int64_t compute(const CSRGraph<void>& graph,
                                         std::span<const int64_t> edge_weights) {
        const std::size_t n = static_cast<std::size_t>(graph.num_vertices());
        assert(n >= 2U);
        const EdgeIndex* row_ptr = graph.row_ptr_data();
        const VertexId* col_idx = graph.col_idx_data();

        MaxFlowEngine<int64_t> engine(n);
        for (std::size_t u = 0; u < n; ++u) {
            for (EdgeIndex e = row_ptr[u]; e < row_ptr[u + 1U]; ++e) {
                const VertexId v = col_idx[e];
                const int64_t w = edge_weights[static_cast<std::size_t>(e)];
                if (static_cast<std::size_t>(v) != u && w > 0) {
                    engine.add_edge(static_cast<VertexId>(u), v, w);
                }
            }
        }

        int64_t best = std::numeric_limits<int64_t>::max();
        for (VertexId t = 1U; t < static_cast<VertexId>(n); ++t) {
            const auto flow_res = engine.dinic(0U, t);
            best = std::min(best, flow_res.max_flow);
            if (best == 0) {
                break;
            }
        }
        return best;
    }
};

/**
 * @struct BGLStyleStoerWagnerOracle
 * @brief Boost Graph Library stoer_wagner_min_cut equivalent classic O(V^3) single-pair
 * contraction Stoer-Wagner oracle over a dense weight matrix (no NOI multi-contraction, no heap).
 */
struct BGLStyleStoerWagnerOracle {
    template <typename WeightType>
    [[nodiscard]] static WeightType compute(const CSRGraph<void>& graph,
                                            std::span<const WeightType> edge_weights) {
        const std::size_t n = static_cast<std::size_t>(graph.num_vertices());
        std::vector<WeightType> adj(n * n, WeightType{0});
        const EdgeIndex* row_ptr = graph.row_ptr_data();
        const VertexId* col_idx = graph.col_idx_data();
        for (std::size_t u = 0; u < n; ++u) {
            for (EdgeIndex e = row_ptr[u]; e < row_ptr[u + 1U]; ++e) {
                const std::size_t v = static_cast<std::size_t>(col_idx[e]);
                if (u != v) {
                    adj[u * n + v] += edge_weights[static_cast<std::size_t>(e)];
                }
            }
        }

        std::vector<std::size_t> verts(n);
        std::iota(verts.begin(), verts.end(), std::size_t{0});
        WeightType best = std::numeric_limits<WeightType>::max();

        std::vector<WeightType> w_to_a(n);
        std::vector<uint8_t> added(n);

        for (std::size_t rem = n; rem > 1U; --rem) {
            std::fill(w_to_a.begin(), w_to_a.end(), WeightType{0});
            std::fill(added.begin(), added.end(), 0U);

            std::size_t prev_idx = 0U;
            std::size_t last_idx = 0U;
            for (std::size_t step = 0; step < rem; ++step) {
                std::size_t sel = 0U;
                bool found = false;
                for (std::size_t i = 0; i < rem; ++i) {
                    const std::size_t v = verts[i];
                    if (added[v] != 0U) {
                        continue;
                    }
                    if (!found || w_to_a[v] > w_to_a[verts[sel]]) {
                        sel = i;
                        found = true;
                    }
                }
                const std::size_t u = verts[sel];
                added[u] = 1U;
                prev_idx = last_idx;
                last_idx = sel;

                if (step + 1U == rem) {
                    if (w_to_a[u] < best) {
                        best = w_to_a[u];
                    }
                    const std::size_t s = verts[prev_idx];
                    const std::size_t t = verts[last_idx];
                    for (std::size_t i = 0; i < rem; ++i) {
                        const std::size_t v = verts[i];
                        if (v != s && v != t) {
                            adj[s * n + v] += adj[t * n + v];
                            adj[v * n + s] += adj[v * n + t];
                        }
                    }
                    verts[last_idx] = verts[rem - 1U];
                } else {
                    for (std::size_t i = 0; i < rem; ++i) {
                        const std::size_t v = verts[i];
                        if (added[v] == 0U) {
                            w_to_a[v] += adj[u * n + v];
                        }
                    }
                }
            }
        }
        return best;
    }
};

/**
 * @struct LemonStyleNagamochiIbarakiOracle
 * @brief LEMON NagamochiIbaraki-equivalent integer global min-cut oracle implementing MAO prefix
 * cuts (`alpha += sum - 2 * v`) and batch contraction of edges with `cut >= pmc`.
 */
struct LemonStyleNagamochiIbarakiOracle {
    [[nodiscard]] static int64_t compute(const CSRGraph<void>& graph,
                                         std::span<const int64_t> edge_weights) {
        const std::size_t n = static_cast<std::size_t>(graph.num_vertices());
        std::vector<std::vector<std::pair<std::size_t, int64_t>>> adj(n);
        const EdgeIndex* row_ptr = graph.row_ptr_data();
        const VertexId* col_idx = graph.col_idx_data();

        int64_t min_cut = std::numeric_limits<int64_t>::max();
        for (std::size_t u = 0; u < n; ++u) {
            int64_t sum = 0;
            for (EdgeIndex e = row_ptr[u]; e < row_ptr[u + 1U]; ++e) {
                const std::size_t v = static_cast<std::size_t>(col_idx[e]);
                const int64_t w = edge_weights[static_cast<std::size_t>(e)];
                if (u != v && w > 0) {
                    adj[u].emplace_back(v, w);
                    sum += w;
                }
            }
            min_cut = std::min(min_cut, sum);
        }
        if (min_cut == 0) {
            return 0;
        }

        std::size_t active_n = n;
        while (active_n > 1U && min_cut > 0) {
            std::vector<int64_t> deg(active_n, 0);
            for (std::size_t u = 0; u < active_n; ++u) {
                for (const auto& [v, w] : adj[u]) {
                    (void)v;
                    deg[u] += w;
                }
            }

            std::vector<int64_t> key(active_n, 0);
            std::vector<uint8_t> visited(active_n, 0U);
            using PQItem = std::pair<int64_t, std::size_t>;
            std::priority_queue<PQItem> pq;
            pq.emplace(0, 0U);

            std::vector<std::size_t> order;
            order.reserve(active_n);
            std::vector<std::tuple<std::size_t, std::size_t, int64_t>> cert_edges;

            int64_t alpha = 0;
            int64_t pmc = std::numeric_limits<int64_t>::max();

            while (!pq.empty()) {
                const auto [kv, u] = pq.top();
                pq.pop();
                if (visited[u] != 0U) {
                    continue;
                }
                visited[u] = 1U;
                order.push_back(u);
                alpha += deg[u] - 2 * kv;
                if (order.size() < active_n) {
                    pmc = std::min(pmc, alpha);
                }

                for (const auto& [v, w] : adj[u]) {
                    if (visited[v] == 0U) {
                        key[v] += w;
                        cert_edges.emplace_back(u, v, key[v]);
                        pq.emplace(key[v], v);
                    }
                }
            }

            if (order.size() < active_n) {
                return 0;
            }
            if (pmc < min_cut) {
                min_cut = pmc;
                if (min_cut == 0) {
                    return 0;
                }
            }

            DisjointSetUnion dsu(active_n);
            for (const auto& [u, v, cut_lb] : cert_edges) {
                if (cut_lb >= pmc) {
                    dsu.unite(static_cast<VertexId>(u), static_cast<VertexId>(v));
                }
            }
            // Fallback guarantee: contract last pair of MAO if pmc was strictly larger than all
            // cert_edges (e.g., equal-weight ties).
            dsu.unite(static_cast<VertexId>(order[order.size() - 2U]),
                      static_cast<VertexId>(order.back()));

            std::vector<std::size_t> remap(active_n, 0U);
            std::size_t next_n = 0U;
            for (std::size_t u = 0; u < active_n; ++u) {
                if (dsu.find(static_cast<VertexId>(u)) == static_cast<VertexId>(u)) {
                    remap[u] = next_n++;
                }
            }
            for (std::size_t u = 0; u < active_n; ++u) {
                remap[u] = remap[static_cast<std::size_t>(dsu.find(static_cast<VertexId>(u)))];
            }
            if (next_n <= 1U) {
                break;
            }

            std::vector<std::vector<std::pair<std::size_t, int64_t>>> next_adj(next_n);
            for (std::size_t u = 0; u < active_n; ++u) {
                const std::size_t ru = remap[u];
                for (const auto& [v, w] : adj[u]) {
                    const std::size_t rv = remap[v];
                    if (ru != rv) {
                        next_adj[ru].emplace_back(rv, w);
                    }
                }
            }
            for (std::size_t u = 0; u < next_n; ++u) {
                auto& row = next_adj[u];
                std::sort(row.begin(), row.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                std::size_t out = 0U;
                for (std::size_t i = 0; i < row.size(); ++i) {
                    if (out > 0U && row[out - 1U].first == row[i].first) {
                        row[out - 1U].second += row[i].second;
                    } else {
                        row[out++] = row[i];
                    }
                }
                row.resize(out);
            }

            adj = std::move(next_adj);
            active_n = next_n;
        }
        return min_cut;
    }
};

/**
 * @brief Generates a diverse random weighted undirected graph (Erdos-Renyi, clustered barbell,
 * disconnected, zero-weight edges, self-loops, or tree + chords).
 */
template <typename WeightType>
[[nodiscard]] inline WeightedCSRInstance<WeightType>
generate_random_weighted_graph(std::mt19937_64& rng, std::size_t num_v, int topology_kind) {
    std::vector<std::tuple<VertexId, VertexId, WeightType>> edges;
    auto rand_weight = [&](bool allow_zero) -> WeightType {
        if (allow_zero && (rng() % 10U) == 0U) {
            return WeightType{0};
        }
        if constexpr (std::floating_point<WeightType>) {
            // Exact binary fractions (multiples of 1/16) plus general real values to stress both
            // exact ties and general floating-point accumulation.
            if ((rng() % 2U) == 0U) {
                return static_cast<WeightType>((rng() % 256U) + 1U) / WeightType{16};
            }
            return static_cast<WeightType>((rng() % 10000U) + 1U) * WeightType{0.013};
        } else {
            return static_cast<WeightType>((rng() % 100U) + 1U);
        }
    };

    if (topology_kind == 0) {
        // Random Erdos-Renyi with variable density + occasional self-loops & zero weights.
        const std::size_t max_possible = (num_v * (num_v - 1U)) / 2U;
        const std::size_t edge_cnt =
            (max_possible == 0U) ? 0U
                                 : (rng() % (std::min<std::size_t>(max_possible * 2U, 300U) + 1U));
        edges.reserve(edge_cnt);
        for (std::size_t i = 0; i < edge_cnt; ++i) {
            const VertexId u = static_cast<VertexId>(rng() % num_v);
            const VertexId v = static_cast<VertexId>(rng() % num_v);
            edges.emplace_back(u, v, rand_weight(/*allow_zero=*/true));
        }
    } else if (topology_kind == 1 && num_v >= 4U) {
        // Clustered barbell: two dense clusters connected by 1..3 light bridge edges.
        const std::size_t split = 1U + static_cast<std::size_t>(rng() % (num_v - 2U));
        for (std::size_t u = 0; u < split; ++u) {
            for (std::size_t v = u + 1U; v < split; ++v) {
                if ((rng() % 3U) != 0U) {
                    edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v),
                                       static_cast<WeightType>(10) * rand_weight(false));
                }
            }
        }
        for (std::size_t u = split; u < num_v; ++u) {
            for (std::size_t v = u + 1U; v < num_v; ++v) {
                if ((rng() % 3U) != 0U) {
                    edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v),
                                       static_cast<WeightType>(10) * rand_weight(false));
                }
            }
        }
        const std::size_t bridges = 1U + static_cast<std::size_t>(rng() % 3U);
        for (std::size_t b = 0; b < bridges; ++b) {
            const VertexId u = static_cast<VertexId>(rng() % split);
            const VertexId v = static_cast<VertexId>(split + (rng() % (num_v - split)));
            edges.emplace_back(u, v, rand_weight(/*allow_zero=*/true));
        }
    } else {
        // Spanning tree backbone + random extra chords (guarantees connected with sparse cuts).
        for (std::size_t v = 1U; v < num_v; ++v) {
            const VertexId p = static_cast<VertexId>(rng() % v);
            edges.emplace_back(p, static_cast<VertexId>(v), rand_weight(/*allow_zero=*/false));
        }
        const std::size_t chords = rng() % (num_v * 2U + 1U);
        for (std::size_t c = 0; c < chords; ++c) {
            const VertexId u = static_cast<VertexId>(rng() % num_v);
            const VertexId v = static_cast<VertexId>(rng() % num_v);
            edges.emplace_back(u, v, rand_weight(/*allow_zero=*/true));
        }
    }

    return build_weighted_csr<WeightType>(num_v, edges);
}

} // namespace algoat::graph::test

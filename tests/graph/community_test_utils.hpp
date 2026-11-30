#pragma once

#include "algoat/graph/csr_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace algoat::graph::test_utils {

// Independent O(V + E) Newman-Girvan modularity oracle with resolution gamma.
// Follows the exact adjacency matrix definition:
//   Q = (1 / 2m) * sum_{i,j} (A_ij - gamma * k_i * k_j / 2m) * delta(c_i, c_j)
// where A_ij = w_ij for i != j, and A_ii = 2 * w_ii for self-loops.
template <typename WeightType>
[[nodiscard]] inline double reference_modularity(const CSRGraph<WeightType>& graph,
                                                 const std::vector<std::size_t>& node_to_community,
                                                 double resolution = 1.0) {
    const std::size_t n = graph.num_vertices();
    if (n == 0 || node_to_community.size() != n) {
        return 0.0;
    }

    std::size_t max_comm = 0;
    for (std::size_t c : node_to_community) {
        max_comm = std::max(max_comm, c);
    }
    const std::size_t num_c = max_comm + 1;

    std::vector<double> comm_in_twice(num_c, 0.0);
    std::vector<double> comm_tot(num_c, 0.0);
    double two_m = 0.0;

    for (VertexId u = 0; u < static_cast<VertexId>(n); ++u) {
        const std::size_t cu = node_to_community[u];
        const auto neigh = graph.out_neighbors(u);
        double deg_u = 0.0;

        if constexpr (std::is_void_v<WeightType>) {
            for (const VertexId v : neigh) {
                const double w = (u == v) ? 2.0 : 1.0;
                deg_u += w;
                if (node_to_community[v] == cu) {
                    comm_in_twice[cu] += w;
                }
            }
        } else {
            const auto weights = graph.out_weights(u);
            for (std::size_t idx = 0; idx < neigh.size(); ++idx) {
                const VertexId v = neigh[idx];
                const double raw_w = static_cast<double>(weights[idx]);
                const double w = (u == v) ? (2.0 * raw_w) : raw_w;
                deg_u += w;
                if (node_to_community[v] == cu) {
                    comm_in_twice[cu] += w;
                }
            }
        }

        comm_tot[cu] += deg_u;
        two_m += deg_u;
    }

    if (two_m <= 0.0) {
        return 0.0;
    }

    double q = 0.0;
    for (std::size_t c = 0; c < num_c; ++c) {
        if (comm_tot[c] > 0.0 || comm_in_twice[c] > 0.0) {
            const double frac_in = comm_in_twice[c] / two_m;
            const double frac_tot = comm_tot[c] / two_m;
            q += frac_in - resolution * frac_tot * frac_tot;
        }
    }
    return q;
}

// Counts how many communities induce a disconnected subgraph (using positive-weight edges).
template <typename WeightType>
[[nodiscard]] inline std::size_t
count_disconnected_communities(const CSRGraph<WeightType>& graph,
                               const std::vector<std::size_t>& node_to_community,
                               std::size_t num_communities) {
    const std::size_t n = graph.num_vertices();
    if (n == 0 || num_communities == 0) {
        return 0;
    }

    std::vector<std::vector<VertexId>> members(num_communities);
    for (std::size_t u = 0; u < n; ++u) {
        if (node_to_community[u] < num_communities) {
            members[node_to_community[u]].push_back(static_cast<VertexId>(u));
        }
    }

    std::vector<uint8_t> visited(n, 0);
    std::queue<VertexId> bfs;
    std::size_t disconnected = 0;

    for (std::size_t c = 0; c < num_communities; ++c) {
        const auto& verts = members[c];
        if (verts.size() <= 1) {
            continue;
        }
        visited[verts[0]] = 1;
        bfs.push(verts[0]);
        std::size_t reached = 0;

        while (!bfs.empty()) {
            const VertexId u = bfs.front();
            bfs.pop();
            ++reached;

            const auto neigh = graph.out_neighbors(u);
            if constexpr (std::is_void_v<WeightType>) {
                for (const VertexId v : neigh) {
                    if (node_to_community[v] == c && !visited[v]) {
                        visited[v] = 1;
                        bfs.push(v);
                    }
                }
            } else {
                const auto weights = graph.out_weights(u);
                for (std::size_t idx = 0; idx < neigh.size(); ++idx) {
                    const VertexId v = neigh[idx];
                    if (static_cast<double>(weights[idx]) > 0.0 && node_to_community[v] == c &&
                        !visited[v]) {
                        visited[v] = 1;
                        bfs.push(v);
                    }
                }
            }
        }

        if (reached != verts.size()) {
            ++disconnected;
        }
        for (const VertexId u : verts) {
            visited[u] = 0;
        }
    }
    return disconnected;
}

// Verifies that node_to_community has length |V| and uses every ID in [0, num_communities).
[[nodiscard]] inline bool
is_valid_canonical_partition(const std::vector<std::size_t>& node_to_community,
                             std::size_t num_vertices, std::size_t num_communities) {
    if (node_to_community.size() != num_vertices) {
        return false;
    }
    if (num_vertices == 0) {
        return num_communities == 0;
    }
    if (num_communities == 0 || num_communities > num_vertices) {
        return false;
    }
    std::vector<std::size_t> counts(num_communities, 0);
    for (std::size_t c : node_to_community) {
        if (c >= num_communities) {
            return false;
        }
        ++counts[c];
    }
    for (std::size_t cnt : counts) {
        if (cnt == 0) {
            return false;
        }
    }
    return true;
}

// Canonical Zachary's Karate Club graph (34 vertices, 78 undirected edges).
[[nodiscard]] inline CSRGraph<void> build_zachary_karate_club() {
    static const std::vector<std::pair<VertexId, VertexId>> edges = {
        {0, 1},   {0, 2},   {0, 3},   {0, 4},   {0, 5},   {0, 6},   {0, 7},   {0, 8},   {0, 10},
        {0, 11},  {0, 12},  {0, 13},  {0, 17},  {0, 19},  {0, 21},  {0, 31},  {1, 2},   {1, 3},
        {1, 7},   {1, 13},  {1, 17},  {1, 19},  {1, 21},  {1, 30},  {2, 3},   {2, 7},   {2, 8},
        {2, 9},   {2, 13},  {2, 27},  {2, 28},  {2, 32},  {3, 7},   {3, 12},  {3, 13},  {4, 6},
        {4, 10},  {5, 6},   {5, 10},  {5, 16},  {6, 16},  {8, 30},  {8, 32},  {8, 33},  {9, 33},
        {13, 33}, {14, 32}, {14, 33}, {15, 32}, {15, 33}, {18, 32}, {18, 33}, {19, 33}, {20, 32},
        {20, 33}, {22, 32}, {22, 33}, {23, 25}, {23, 27}, {23, 29}, {23, 32}, {23, 33}, {24, 25},
        {24, 27}, {24, 31}, {25, 31}, {26, 29}, {26, 33}, {27, 33}, {28, 31}, {28, 33}, {29, 32},
        {29, 33}, {30, 32}, {30, 33}, {31, 32}, {31, 33}, {32, 33}};
    return CSRGraph<void>::build_from_edges(34, edges, false);
}

// Normalized Mutual Information (NMI) between two partitions of [0, n).
[[nodiscard]] inline double compute_nmi(const std::vector<std::size_t>& p1,
                                        const std::vector<std::size_t>& p2) {
    const std::size_t n = p1.size();
    if (n == 0 || p2.size() != n) {
        return 1.0;
    }

    std::size_t k1 = 0;
    std::size_t k2 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        k1 = std::max(k1, p1[i] + 1);
        k2 = std::max(k2, p2[i] + 1);
    }

    std::vector<std::size_t> c1(k1, 0);
    std::vector<std::size_t> c2(k2, 0);
    std::vector<std::size_t> joint(k1 * k2, 0);

    for (std::size_t i = 0; i < n; ++i) {
        ++c1[p1[i]];
        ++c2[p2[i]];
        ++joint[p1[i] * k2 + p2[i]];
    }

    const double dn = static_cast<double>(n);
    double h1 = 0.0;
    for (std::size_t i = 0; i < k1; ++i) {
        if (c1[i] > 0) {
            const double p = static_cast<double>(c1[i]) / dn;
            h1 -= p * std::log(p);
        }
    }
    double h2 = 0.0;
    for (std::size_t j = 0; j < k2; ++j) {
        if (c2[j] > 0) {
            const double p = static_cast<double>(c2[j]) / dn;
            h2 -= p * std::log(p);
        }
    }

    double mi = 0.0;
    for (std::size_t i = 0; i < k1; ++i) {
        if (c1[i] == 0) {
            continue;
        }
        for (std::size_t j = 0; j < k2; ++j) {
            const std::size_t nij = joint[i * k2 + j];
            if (nij == 0) {
                continue;
            }
            const double pij = static_cast<double>(nij) / dn;
            const double pi = static_cast<double>(c1[i]) / dn;
            const double pj = static_cast<double>(c2[j]) / dn;
            mi += pij * std::log(pij / (pi * pj));
        }
    }

    if (h1 + h2 <= 1e-15) {
        return 1.0;
    }
    return 2.0 * mi / (h1 + h2);
}

// LFR-like planted-partition benchmark generator with controllable mixing parameter mu.
struct PlantedGraph {
    CSRGraph<void> graph;
    std::vector<std::size_t> ground_truth;
};

[[nodiscard]] inline PlantedGraph generate_planted_partition(std::size_t num_communities,
                                                             std::size_t comm_size, double p_in,
                                                             double p_out, uint64_t seed) {
    const std::size_t n = num_communities * comm_size;
    std::vector<std::size_t> truth(n);
    for (std::size_t u = 0; u < n; ++u) {
        truth[u] = u / comm_size;
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<std::pair<VertexId, VertexId>> edges;

    for (std::size_t u = 0; u < n; ++u) {
        for (std::size_t v = u + 1; v < n; ++v) {
            const double p = (truth[u] == truth[v]) ? p_in : p_out;
            if (dist(rng) < p) {
                edges.emplace_back(static_cast<VertexId>(u), static_cast<VertexId>(v));
            }
        }
    }

    return {CSRGraph<void>::build_from_edges(n, edges, false), std::move(truth)};
}

} // namespace algoat::graph::test_utils

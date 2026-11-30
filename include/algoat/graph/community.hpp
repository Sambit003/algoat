/**
 * @file community.hpp
 * @brief High-performance Louvain and Leiden community detection engines over static CSRGraph.
 *
 * Implements:
 * 1. Leiden three-phase community detection (Traag, Waltman, & van Eck, Scientific Reports 2019):
 *    queue-based fast local moving, well-connected partition refinement guaranteeing 0%
 *    disconnected communities, and linear O(V + E) graph contraction preserving coarse partitions.
 * 2. Louvain two-phase community detection (Blondel et al., J. Stat. Mech. 2008) with resolution
 *    parameter support (Newman-Girvan / Reichardt-Bornholdt modularity).
 * 3. AVX2 + FMA SIMD-accelerated modularity Delta-Q evaluation over contiguous candidate arrays
 *    with numerically matching scalar fallback.
 */

#pragma once

#include "algoat/graph/csr_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__) && !defined(ALGOAT_COMMUNITY_SCALAR_ONLY)
#include <immintrin.h>
#endif

namespace algoat::graph {

/**
 * @struct CommunityResult
 * @brief Output partition and Newman-Girvan modularity score for community detection.
 */
struct CommunityResult {
    std::vector<std::size_t> node_to_community;
    std::size_t num_communities{0};
    double modularity{0.0};
};

/**
 * @enum CommunityMethod
 * @brief Community detection engine selector.
 */
enum class CommunityMethod : uint8_t { Louvain, Leiden };

namespace detail {

using AlignedDoubleVector = std::vector<double, AlignedAllocator<double, 64>>;

inline constexpr uint64_t kCommunityDefaultSeed = 0x9E3779B97F4A7C15ULL;
inline constexpr double kModularityImprovementEps = 1e-12;
inline constexpr double kWellConnectedEps = 1e-15;
inline constexpr double kLeidenRefinementTheta = 0.01;
inline constexpr std::size_t kMaxLocalMovingSweeps = 128;

/**
 * @struct CompactGraph
 * @brief 64-byte aligned internal CSR graph separating non-loop edges from self-loops.
 *
 * Non-loop undirected edges {u, v} (u != v) are stored symmetrically in col_idx/weights.
 * Self-loops on u are stored once in self_loop[u] and contribute 2 * self_loop[u] to degree[u]
 * and two_m, keeping modularity strictly invariant across hierarchical contraction levels.
 */
struct CompactGraph {
    std::size_t num_vertices{0};
    AlignedEdgeVector row_ptr;
    AlignedVertexVector col_idx;
    AlignedDoubleVector weights;
    AlignedDoubleVector self_loop;
    AlignedDoubleVector degree;
    double two_m{0.0};
};

template <typename WeightType>
[[nodiscard]] inline CompactGraph build_compact_graph(const CSRGraph<WeightType>& graph) {
    if (graph.is_directed()) {
        throw std::invalid_argument("detect_communities: undirected CSRGraph required");
    }

    CompactGraph cg;
    const std::size_t n = graph.num_vertices();
    cg.num_vertices = n;
    cg.row_ptr.assign(n + 1, 0);
    cg.self_loop.assign(n, 0.0);
    cg.degree.assign(n, 0.0);

    if (n == 0) {
        return cg;
    }

    double max_weight = 1.0;
    if constexpr (!std::is_void_v<WeightType>) {
        max_weight = 0.0;
        for (std::size_t u = 0; u < n; ++u) {
            const auto out_w = graph.out_weights(static_cast<VertexId>(u));
            for (const auto raw_w : out_w) {
                const double w = static_cast<double>(raw_w);
                if (!std::isfinite(w) || w < 0.0) {
                    throw std::invalid_argument(
                        "detect_communities: edge weights must be finite and non-negative");
                }
                if (w > max_weight) {
                    max_weight = w;
                }
            }
        }
        if (max_weight == 0.0) {
            return cg;
        }
    }

    cg.col_idx.reserve(graph.num_edges());
    cg.weights.reserve(graph.num_edges());

    double total_deg = 0.0;
    for (std::size_t u = 0; u < n; ++u) {
        const auto u_id = static_cast<VertexId>(u);
        const auto neigh = graph.out_neighbors(u_id);
        double deg_u = 0.0;

        if constexpr (std::is_void_v<WeightType>) {
            for (const VertexId v : neigh) {
                if (v == u_id) {
                    cg.self_loop[u] += 1.0;
                    deg_u += 2.0;
                } else {
                    cg.col_idx.push_back(v);
                    cg.weights.push_back(1.0);
                    deg_u += 1.0;
                }
            }
        } else {
            const auto out_w = graph.out_weights(u_id);
            for (std::size_t idx = 0; idx < neigh.size(); ++idx) {
                const double raw_w = static_cast<double>(out_w[idx]);
                if (raw_w == 0.0) {
                    continue;
                }
                // Normalize positive weights into (0, 1] for scale-invariant modularity and
                // overflow/underflow immunity in m*m and Leiden refinement.
                const double w = raw_w / max_weight;
                const VertexId v = neigh[idx];
                if (v == u_id) {
                    cg.self_loop[u] += w;
                    deg_u += 2.0 * w;
                } else {
                    cg.col_idx.push_back(v);
                    cg.weights.push_back(w);
                    deg_u += w;
                }
            }
        }

        cg.degree[u] = deg_u;
        total_deg += deg_u;
        cg.row_ptr[u + 1] = static_cast<EdgeIndex>(cg.col_idx.size());
    }

    if (!std::isfinite(total_deg)) {
        throw std::overflow_error("detect_communities: total edge weight overflows double");
    }

    cg.two_m = total_deg;
    return cg;
}

[[nodiscard]] inline double compute_compact_modularity(const CompactGraph& graph,
                                                       const std::vector<std::size_t>& comm,
                                                       std::size_t num_comms, double resolution) {
    if (graph.num_vertices == 0 || graph.two_m <= 0.0 || num_comms == 0) {
        return 0.0;
    }

    std::vector<double> comm_in_twice(num_comms, 0.0);
    std::vector<double> comm_tot(num_comms, 0.0);

    for (std::size_t u = 0; u < graph.num_vertices; ++u) {
        const std::size_t cu = comm[u];
        comm_tot[cu] += graph.degree[u];
        comm_in_twice[cu] += 2.0 * graph.self_loop[u];

        const EdgeIndex begin = graph.row_ptr[u];
        const EdgeIndex end = graph.row_ptr[u + 1];
        for (EdgeIndex e = begin; e < end; ++e) {
            if (comm[graph.col_idx[e]] == cu) {
                comm_in_twice[cu] += graph.weights[e];
            }
        }
    }

    const double inv_two_m = 1.0 / graph.two_m;
    double q = 0.0;
    for (std::size_t c = 0; c < num_comms; ++c) {
        if (comm_tot[c] > 0.0 || comm_in_twice[c] > 0.0) {
            const double frac_in = comm_in_twice[c] * inv_two_m;
            const double frac_tot = comm_tot[c] * inv_two_m;
            q += frac_in - resolution * frac_tot * frac_tot;
        }
    }
    return q;
}

[[nodiscard]] inline std::size_t canonicalize_partition(std::vector<std::size_t>& comm) {
    const std::size_t n = comm.size();
    if (n == 0) {
        return 0;
    }

    std::size_t max_id = 0;
    for (std::size_t c : comm) {
        max_id = std::max(max_id, c);
    }

    constexpr std::size_t kUnmapped = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> remap(max_id + 1, kUnmapped);
    std::size_t next_id = 0;

    for (std::size_t u = 0; u < n; ++u) {
        std::size_t& mapped = remap[comm[u]];
        if (mapped == kUnmapped) {
            mapped = next_id++;
        }
        comm[u] = mapped;
    }
    return next_id;
}

/**
 * @brief Evaluates Delta-Q insert scores across candidate neighboring communities using AVX2 FMA.
 *
 * Computes score[j] = fma(-penalty_coeff, cand_sigma_tot[j], cand_k_in[j] * inv_m) for all
 * j in [0, count) and returns {best_index, best_score} with strict lowest-index tie-breaking.
 */
[[nodiscard]] inline std::pair<std::size_t, double>
select_best_community_delta_q(const double* cand_k_in, const double* cand_sigma_tot,
                              std::size_t count, double inv_m, double penalty_coeff) noexcept {
    if (count == 0) {
        return {0, -std::numeric_limits<double>::infinity()};
    }

    std::size_t best_idx = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    std::size_t j = 0;

#if defined(__AVX2__) && defined(__FMA__) && !defined(ALGOAT_COMMUNITY_SCALAR_ONLY)
    if (count >= 4) {
        const __m256d v_inv_m = _mm256_set1_pd(inv_m);
        const __m256d v_penalty = _mm256_set1_pd(penalty_coeff);
        __m256d v_best_val = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
        __m256d v_best_idx = _mm256_set1_pd(0.0);
        __m256d v_cur_idx = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
        const __m256d v_step = _mm256_set1_pd(4.0);

        for (; j + 4 <= count; j += 4) {
            const __m256d v_kin = _mm256_loadu_pd(cand_k_in + j);
            const __m256d v_sig = _mm256_loadu_pd(cand_sigma_tot + j);
            const __m256d v_gain = _mm256_mul_pd(v_kin, v_inv_m);
            const __m256d v_dq = _mm256_fnmadd_pd(v_penalty, v_sig, v_gain);
            const __m256d v_mask = _mm256_cmp_pd(v_dq, v_best_val, _CMP_GT_OQ);
            v_best_val = _mm256_blendv_pd(v_best_val, v_dq, v_mask);
            v_best_idx = _mm256_blendv_pd(v_best_idx, v_cur_idx, v_mask);
            v_cur_idx = _mm256_add_pd(v_cur_idx, v_step);
        }

        alignas(32) double lane_vals[4];
        alignas(32) double lane_idxs[4];
        _mm256_store_pd(lane_vals, v_best_val);
        _mm256_store_pd(lane_idxs, v_best_idx);

        for (int lane = 0; lane < 4; ++lane) {
            const auto idx = static_cast<std::size_t>(lane_idxs[lane]);
            if (lane_vals[lane] > best_score || (lane_vals[lane] == best_score && idx < best_idx)) {
                best_score = lane_vals[lane];
                best_idx = idx;
            }
        }
    }
#endif

    for (; j < count; ++j) {
        const double dq = std::fma(-penalty_coeff, cand_sigma_tot[j], cand_k_in[j] * inv_m);
        if (dq > best_score) {
            best_score = dq;
            best_idx = j;
        }
    }

    return {best_idx, best_score};
}

struct ModularityScale {
    double inv_m{0.0};
    double resolution_inv_2m2{0.0};
};

[[nodiscard]] inline ModularityScale make_modularity_scale(double two_m,
                                                           double resolution) noexcept {
    const double m = 0.5 * two_m;
    const double inv_m = 1.0 / m;
    const double resolution_inv_2m2 = (0.5 * resolution) * inv_m * inv_m;
    return {inv_m, resolution_inv_2m2};
}

inline void group_vertices_by_label(const std::vector<std::size_t>& labels, std::size_t num_groups,
                                    std::vector<std::size_t>& group_ptr,
                                    std::vector<VertexId>& group_verts) {
    const std::size_t n = labels.size();
    group_ptr.assign(num_groups + 1, 0);
    for (std::size_t u = 0; u < n; ++u) {
        ++group_ptr[labels[u] + 1];
    }
    for (std::size_t g = 0; g < num_groups; ++g) {
        group_ptr[g + 1] += group_ptr[g];
    }

    group_verts.resize(n);
    std::vector<std::size_t> cursor = group_ptr;
    for (std::size_t u = 0; u < n; ++u) {
        group_verts[cursor[labels[u]]++] = static_cast<VertexId>(u);
    }
}

/**
 * @brief Contracts a CompactGraph into super-nodes in linear O(V + E) time.
 *
 * Uses counting-sort member grouping and timestamped flat weight accumulation (zero hash maps,
 * zero sorting). Intra-community edges become self-loops so degree[su] == sum_{u in su} degree[u]
 * and two_m remain strictly invariant.
 */
[[nodiscard]] inline CompactGraph aggregate_graph(const CompactGraph& graph,
                                                  const std::vector<std::size_t>& node_to_super,
                                                  std::size_t num_super) {
    std::vector<std::size_t> member_ptr;
    std::vector<VertexId> members;
    group_vertices_by_label(node_to_super, num_super, member_ptr, members);

    CompactGraph next;
    next.num_vertices = num_super;
    next.row_ptr.assign(num_super + 1, 0);
    next.self_loop.assign(num_super, 0.0);
    next.degree.assign(num_super, 0.0);
    next.col_idx.reserve(graph.col_idx.size());
    next.weights.reserve(graph.weights.size());

    std::vector<double> accum_weight(num_super, 0.0);
    std::vector<uint32_t> seen_stamp(num_super, 0);
    std::vector<VertexId> touched;
    touched.reserve(64);
    uint32_t stamp = 0;

    for (std::size_t su = 0; su < num_super; ++su) {
        ++stamp;
        touched.clear();
        double loop_w = 0.0;
        double deg_su = 0.0;

        for (std::size_t m_idx = member_ptr[su]; m_idx < member_ptr[su + 1]; ++m_idx) {
            const VertexId u = members[m_idx];
            loop_w += graph.self_loop[u];

            const EdgeIndex begin = graph.row_ptr[u];
            const EdgeIndex end = graph.row_ptr[u + 1];
            for (EdgeIndex e = begin; e < end; ++e) {
                const VertexId v = graph.col_idx[e];
                const double w = graph.weights[e];
                const std::size_t sv = node_to_super[v];

                if (sv == su) {
                    if (u < v) {
                        loop_w += w;
                    }
                } else {
                    if (seen_stamp[sv] != stamp) {
                        seen_stamp[sv] = stamp;
                        accum_weight[sv] = w;
                        touched.push_back(static_cast<VertexId>(sv));
                    } else {
                        accum_weight[sv] += w;
                    }
                }
            }
        }

        next.self_loop[su] = loop_w;
        deg_su += 2.0 * loop_w;
        for (const VertexId sv : touched) {
            const double w = accum_weight[sv];
            next.col_idx.push_back(sv);
            next.weights.push_back(w);
            deg_su += w;
        }
        next.degree[su] = deg_su;
        next.row_ptr[su + 1] = static_cast<EdgeIndex>(next.col_idx.size());
    }

    next.two_m = graph.two_m;
    return next;
}

/**
 * @brief Reusable flat scratch buffers for local moving (Louvain and Leiden Phase 1).
 */
struct LocalMoveScratch {
    std::vector<double> comm_tot;
    std::vector<std::size_t> comm_size;
    std::vector<std::size_t> empty_comms;
    std::vector<double> comm_weight_accum;
    std::vector<uint32_t> comm_stamp;
    std::vector<std::size_t> cand_comms;
    std::vector<double> cand_k_in;
    std::vector<double> cand_sigma_tot;
    uint32_t stamp{0};

    void init(std::size_t n, const CompactGraph& graph, const std::vector<std::size_t>& comm) {
        comm_tot.assign(n, 0.0);
        comm_size.assign(n, 0);
        empty_comms.clear();
        comm_weight_accum.assign(n, 0.0);
        comm_stamp.assign(n, 0);
        cand_comms.clear();
        cand_k_in.clear();
        cand_sigma_tot.clear();
        stamp = 0;

        for (std::size_t u = 0; u < n; ++u) {
            const std::size_t c = comm[u];
            comm_tot[c] += graph.degree[u];
            ++comm_size[c];
        }
        for (std::size_t c = 0; c < n; ++c) {
            if (comm_size[c] == 0) {
                empty_comms.push_back(c);
            }
        }
    }

    void next_stamp() {
        ++stamp;
        if (stamp == 0) {
            std::fill(comm_stamp.begin(), comm_stamp.end(), 0);
            stamp = 1;
        }
    }
};

/**
 * @brief Evaluates and applies the optimal single-node move for vertex u.
 * @return true if u moved to a different community.
 */
[[nodiscard]] inline bool try_move_vertex(const CompactGraph& graph, std::size_t u,
                                          std::vector<std::size_t>& comm, LocalMoveScratch& s,
                                          double inv_m, double resolution_inv_2m2,
                                          bool allow_empty_move) {
    const double k_u = graph.degree[u];
    if (k_u <= 0.0) {
        return false;
    }

    const EdgeIndex begin = graph.row_ptr[u];
    const EdgeIndex end = graph.row_ptr[u + 1];
    if (begin == end) {
        return false;
    }

    const std::size_t c_old = comm[u];
    s.comm_tot[c_old] -= k_u;
    --s.comm_size[c_old];

    s.next_stamp();
    const uint32_t cur_stamp = s.stamp;
    s.cand_comms.clear();

    for (EdgeIndex e = begin; e < end; ++e) {
        const std::size_t c = comm[graph.col_idx[e]];
        const double w = graph.weights[e];
        if (s.comm_stamp[c] != cur_stamp) {
            s.comm_stamp[c] = cur_stamp;
            s.comm_weight_accum[c] = w;
            s.cand_comms.push_back(c);
        } else {
            s.comm_weight_accum[c] += w;
        }
    }

    const std::size_t num_cand = s.cand_comms.size();
    s.cand_k_in.resize(num_cand);
    s.cand_sigma_tot.resize(num_cand);
    for (std::size_t idx = 0; idx < num_cand; ++idx) {
        const std::size_t c = s.cand_comms[idx];
        s.cand_k_in[idx] = s.comm_weight_accum[c];
        s.cand_sigma_tot[idx] = s.comm_tot[c];
    }

    const double penalty_coeff = resolution_inv_2m2 * k_u;
    const double k_u_old = (s.comm_stamp[c_old] == cur_stamp) ? s.comm_weight_accum[c_old] : 0.0;
    const double old_score = std::fma(-penalty_coeff, s.comm_tot[c_old], k_u_old * inv_m);

    const auto [best_idx, best_score] = select_best_community_delta_q(
        s.cand_k_in.data(), s.cand_sigma_tot.data(), num_cand, inv_m, penalty_coeff);

    std::size_t target_comm = c_old;
    double target_score = old_score;

    if (num_cand > 0 && best_score - target_score > kModularityImprovementEps) {
        target_comm = s.cand_comms[best_idx];
        target_score = best_score;
    }

    if (allow_empty_move && s.comm_size[c_old] > 0 && !s.empty_comms.empty() &&
        0.0 - target_score > kModularityImprovementEps) {
        target_comm = s.empty_comms.back();
        s.empty_comms.pop_back();
    }

    comm[u] = target_comm;
    s.comm_tot[target_comm] += k_u;
    ++s.comm_size[target_comm];

    if (target_comm != c_old) {
        if (s.comm_size[c_old] == 0) {
            s.empty_comms.push_back(c_old);
        }
        return true;
    }
    return false;
}

/**
 * @brief Louvain two-phase community detection (Blondel et al., 2008).
 */
[[nodiscard]] inline std::vector<std::size_t>
run_louvain(const CompactGraph& base, double resolution, std::size_t max_iterations) {
    const std::size_t orig_n = base.num_vertices;
    std::vector<std::size_t> orig_to_comm(orig_n);
    std::iota(orig_to_comm.begin(), orig_to_comm.end(), std::size_t{0});

    std::mt19937_64 rng(kCommunityDefaultSeed);
    CompactGraph curr = base;
    LocalMoveScratch scratch;

    const ModularityScale scale = make_modularity_scale(base.two_m, resolution);

    for (std::size_t level = 0; level < max_iterations; ++level) {
        const std::size_t n = curr.num_vertices;
        std::vector<std::size_t> comm(n);
        std::iota(comm.begin(), comm.end(), std::size_t{0});
        scratch.init(n, curr, comm);

        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});

        bool any_moved_in_level = false;
        for (std::size_t sweep = 0; sweep < kMaxLocalMovingSweeps; ++sweep) {
            std::shuffle(order.begin(), order.end(), rng);
            bool moved_in_sweep = false;

            for (const std::size_t u : order) {
                if (try_move_vertex(curr, u, comm, scratch, scale.inv_m, scale.resolution_inv_2m2,
                                    /*allow_empty_move=*/false)) {
                    moved_in_sweep = true;
                    any_moved_in_level = true;
                }
            }
            if (!moved_in_sweep) {
                break;
            }
        }

        if (!any_moved_in_level) {
            break;
        }

        const std::size_t num_comms = canonicalize_partition(comm);
        for (std::size_t u = 0; u < orig_n; ++u) {
            orig_to_comm[u] = comm[orig_to_comm[u]];
        }

        if (num_comms == n || num_comms <= 1) {
            break;
        }

        curr = aggregate_graph(curr, comm, num_comms);
    }

    return orig_to_comm;
}

/**
 * @brief Leiden Phase 1: Queue-based fast local moving (Traag et al., 2019).
 */
inline void leiden_move_nodes_fast(const CompactGraph& graph, std::vector<std::size_t>& comm,
                                   LocalMoveScratch& scratch, double inv_m,
                                   double resolution_inv_2m2, std::mt19937_64& rng) {
    const std::size_t n = graph.num_vertices;
    scratch.init(n, graph, comm);

    std::vector<VertexId> order(n);
    std::iota(order.begin(), order.end(), VertexId{0});
    std::shuffle(order.begin(), order.end(), rng);

    std::queue<VertexId> q;
    std::vector<uint8_t> in_queue(n, 1);
    for (const VertexId u : order) {
        q.push(u);
    }

    // Cap total queue visits to guard against pathological floating-point tie cycles.
    const std::size_t visit_limit = std::max<std::size_t>(n * kMaxLocalMovingSweeps, 1024);
    std::size_t visits = 0;

    while (!q.empty() && visits < visit_limit) {
        const VertexId u = q.front();
        q.pop();
        in_queue[u] = 0;
        ++visits;

        if (try_move_vertex(graph, u, comm, scratch, inv_m, resolution_inv_2m2,
                            /*allow_empty_move=*/true)) {
            const std::size_t new_c = comm[u];
            const EdgeIndex begin = graph.row_ptr[u];
            const EdgeIndex end = graph.row_ptr[u + 1];
            for (EdgeIndex e = begin; e < end; ++e) {
                const VertexId v = graph.col_idx[e];
                if (comm[v] != new_c && !in_queue[v]) {
                    in_queue[v] = 1;
                    q.push(v);
                }
            }
        }
    }
}

/**
 * @brief Leiden Phase 2: Well-connected partition refinement (Traag et al., 2019, Alg. A.2).
 *
 * Splits every coarse community S in P into well-connected sub-communities in P_refined,
 * strictly enforcing E(v, C) > 0 and gamma-connectivity so disconnected artifacts are impossible.
 */
[[nodiscard]] inline std::vector<std::size_t>
leiden_refine_partition(const CompactGraph& graph, const std::vector<std::size_t>& coarse_comm,
                        std::size_t num_coarse, double resolution, std::mt19937_64& rng) {
    const std::size_t n = graph.num_vertices;
    const double gamma_eff = resolution / graph.two_m;

    // Group vertices by coarse community S in O(V).
    std::vector<std::size_t> group_ptr;
    std::vector<VertexId> group_verts;
    group_vertices_by_label(coarse_comm, num_coarse, group_ptr, group_verts);

    // Initialize P_refined as singletons.
    std::vector<std::size_t> ref_comm(n);
    std::iota(ref_comm.begin(), ref_comm.end(), std::size_t{0});
    std::vector<double> ref_tot(graph.degree.begin(), graph.degree.end());
    std::vector<std::size_t> ref_size(n, 1);
    std::vector<double> ext_in_s(n, 0.0);

    std::vector<double> sub_weight(n, 0.0);
    std::vector<uint32_t> sub_stamp(n, 0);
    uint32_t stamp = 0;

    std::vector<VertexId> well_connected_nodes;
    std::vector<std::size_t> cand_subs;
    std::vector<std::size_t> eligible_subs;
    std::vector<double> eligible_deltas;
    std::vector<double> cumulative_probs;

    for (std::size_t s = 0; s < num_coarse; ++s) {
        const std::size_t s_begin = group_ptr[s];
        const std::size_t s_end = group_ptr[s + 1];
        if (s_end - s_begin <= 1) {
            continue;
        }

        double comm_s_tot = 0.0;
        for (std::size_t idx = s_begin; idx < s_end; ++idx) {
            comm_s_tot += graph.degree[group_verts[idx]];
        }

        well_connected_nodes.clear();
        for (std::size_t idx = s_begin; idx < s_end; ++idx) {
            const VertexId v = group_verts[idx];
            double e_v_s = 0.0;
            const EdgeIndex begin = graph.row_ptr[v];
            const EdgeIndex end = graph.row_ptr[v + 1];
            for (EdgeIndex e = begin; e < end; ++e) {
                if (coarse_comm[graph.col_idx[e]] == s) {
                    e_v_s += graph.weights[e];
                }
            }
            ext_in_s[v] = e_v_s;
            const double k_v = graph.degree[v];
            if (e_v_s >= gamma_eff * k_v * (comm_s_tot - k_v) - kWellConnectedEps) {
                well_connected_nodes.push_back(v);
            }
        }

        std::shuffle(well_connected_nodes.begin(), well_connected_nodes.end(), rng);

        for (const VertexId v : well_connected_nodes) {
            if (ref_size[ref_comm[v]] != 1) {
                continue;
            }

            ++stamp;
            if (stamp == 0) {
                std::fill(sub_stamp.begin(), sub_stamp.end(), 0);
                stamp = 1;
            }
            cand_subs.clear();

            const EdgeIndex begin = graph.row_ptr[v];
            const EdgeIndex end = graph.row_ptr[v + 1];
            for (EdgeIndex e = begin; e < end; ++e) {
                const VertexId u = graph.col_idx[e];
                if (coarse_comm[u] != s) {
                    continue;
                }
                const std::size_t c = ref_comm[u];
                if (c == static_cast<std::size_t>(v)) {
                    continue;
                }
                const double w = graph.weights[e];
                if (sub_stamp[c] != stamp) {
                    sub_stamp[c] = stamp;
                    sub_weight[c] = w;
                    cand_subs.push_back(c);
                } else {
                    sub_weight[c] += w;
                }
            }

            eligible_subs.clear();
            eligible_deltas.clear();
            const double k_v = graph.degree[v];
            double max_delta = -std::numeric_limits<double>::infinity();

            for (const std::size_t c : cand_subs) {
                const double w_vc = sub_weight[c];
                if (w_vc <= 0.0) {
                    continue;
                }
                const double k_c = ref_tot[c];
                if (ext_in_s[c] < gamma_eff * k_c * (comm_s_tot - k_c) - kWellConnectedEps) {
                    continue;
                }
                const double delta_h = w_vc - gamma_eff * k_v * k_c;
                if (delta_h >= -kWellConnectedEps) {
                    const double clamped_delta = std::max(0.0, delta_h);
                    eligible_subs.push_back(c);
                    eligible_deltas.push_back(clamped_delta);
                    max_delta = std::max(max_delta, clamped_delta);
                }
            }

            if (eligible_subs.empty()) {
                continue;
            }

            std::size_t chosen = eligible_subs[0];
            if (eligible_subs.size() > 1) {
                cumulative_probs.resize(eligible_subs.size());
                double sum_prob = 0.0;
                for (std::size_t i = 0; i < eligible_subs.size(); ++i) {
                    const double scaled = (eligible_deltas[i] - max_delta) / kLeidenRefinementTheta;
                    const double p = (scaled < -700.0) ? 0.0 : std::exp(scaled);
                    sum_prob += p;
                    cumulative_probs[i] = sum_prob;
                }
                if (sum_prob > 0.0) {
                    std::uniform_real_distribution<double> dist(0.0, sum_prob);
                    const double r = dist(rng);
                    auto it = std::lower_bound(cumulative_probs.begin(), cumulative_probs.end(), r);
                    const std::size_t pick =
                        (it == cumulative_probs.end())
                            ? (eligible_subs.size() - 1)
                            : static_cast<std::size_t>(it - cumulative_probs.begin());
                    chosen = eligible_subs[pick];
                }
            }

            ref_comm[v] = chosen;
            ++ref_size[chosen];
            ref_size[v] = 0;
            ref_tot[chosen] += k_v;
            ref_tot[v] = 0.0;
            ext_in_s[chosen] = ext_in_s[chosen] + ext_in_s[v] - 2.0 * sub_weight[chosen];
            ext_in_s[v] = 0.0;
        }
    }

    return ref_comm;
}

/**
 * @brief Leiden three-phase community detection with iterative outer refinement.
 */
[[nodiscard]] inline std::vector<std::size_t>
run_leiden(const CompactGraph& base, double resolution, std::size_t max_iterations) {
    const std::size_t orig_n = base.num_vertices;
    std::vector<std::size_t> best_partition(orig_n);
    std::iota(best_partition.begin(), best_partition.end(), std::size_t{0});
    double best_q = compute_compact_modularity(base, best_partition, orig_n, resolution);

    std::mt19937_64 rng(kCommunityDefaultSeed);
    LocalMoveScratch scratch;

    const ModularityScale scale = make_modularity_scale(base.two_m, resolution);

    for (std::size_t iter = 0; iter < max_iterations; ++iter) {
        CompactGraph curr = base;
        std::vector<std::size_t> curr_comm = best_partition;
        std::vector<std::size_t> orig_to_curr(orig_n);
        std::iota(orig_to_curr.begin(), orig_to_curr.end(), std::size_t{0});

        while (true) {
            leiden_move_nodes_fast(curr, curr_comm, scratch, scale.inv_m, scale.resolution_inv_2m2,
                                   rng);
            const std::size_t num_coarse = canonicalize_partition(curr_comm);

            if (num_coarse == curr.num_vertices) {
                break;
            }

            std::vector<std::size_t> refined =
                leiden_refine_partition(curr, curr_comm, num_coarse, resolution, rng);
            const std::size_t num_refined = canonicalize_partition(refined);

            if (num_refined == curr.num_vertices) {
                // No two super-nodes in curr were well-connected enough to merge;
                // adopting refined (all singletons in curr) preserves 0% disconnected communities.
                curr_comm = std::move(refined);
                break;
            }

            // Aggregate graph by P_refined while preserving coarse partition P on aggregate nodes.
            std::vector<std::size_t> next_comm(num_refined, 0);
            for (std::size_t u = 0; u < curr.num_vertices; ++u) {
                next_comm[refined[u]] = curr_comm[u];
            }
            (void)canonicalize_partition(next_comm);

            for (std::size_t u = 0; u < orig_n; ++u) {
                orig_to_curr[u] = refined[orig_to_curr[u]];
            }

            curr = aggregate_graph(curr, refined, num_refined);
            curr_comm = std::move(next_comm);
        }

        std::vector<std::size_t> candidate(orig_n);
        for (std::size_t u = 0; u < orig_n; ++u) {
            candidate[u] = curr_comm[orig_to_curr[u]];
        }
        const std::size_t num_cand_comms = canonicalize_partition(candidate);
        const double cand_q =
            compute_compact_modularity(base, candidate, num_cand_comms, resolution);

        if (cand_q > best_q + kModularityImprovementEps) {
            best_partition = std::move(candidate);
            best_q = cand_q;
        } else {
            break;
        }
    }

    return best_partition;
}

} // namespace detail

/**
 * @brief Detects communities maximizing Newman-Girvan modularity Q over an undirected CSRGraph.
 *
 * @tparam WeightType Edge weight type of the CSRGraph (defaults to void for unweighted graphs).
 * @param graph Undirected static CSRGraph.
 * @param method Community detection algorithm (CommunityMethod::Leiden or
 * CommunityMethod::Louvain).
 * @param resolution Modularity resolution parameter gamma >= 0.0 (default 1.0).
 * @param max_iterations Maximum optimization iterations / coarsening passes (default 20).
 * @return CommunityResult with contiguous community IDs [0, num_communities) and exact modularity
 * Q.
 */
template <typename WeightType = void>
[[nodiscard]] CommunityResult detect_communities(const CSRGraph<WeightType>& graph,
                                                 CommunityMethod method = CommunityMethod::Leiden,
                                                 double resolution = 1.0,
                                                 std::size_t max_iterations = 20) {
    if (!std::isfinite(resolution) || resolution < 0.0) {
        throw std::invalid_argument(
            "detect_communities: resolution must be finite and non-negative");
    }

    const detail::CompactGraph base = detail::build_compact_graph(graph);
    const std::size_t n = base.num_vertices;

    CommunityResult result;
    if (n == 0) {
        return result;
    }

    if (base.two_m <= 0.0 || max_iterations == 0) {
        result.node_to_community.resize(n);
        std::iota(result.node_to_community.begin(), result.node_to_community.end(), std::size_t{0});
        result.num_communities = n;
        result.modularity =
            detail::compute_compact_modularity(base, result.node_to_community, n, resolution);
        return result;
    }

    if (method == CommunityMethod::Louvain) {
        result.node_to_community = detail::run_louvain(base, resolution, max_iterations);
    } else {
        result.node_to_community = detail::run_leiden(base, resolution, max_iterations);
    }

    result.num_communities = detail::canonicalize_partition(result.node_to_community);
    result.modularity = detail::compute_compact_modularity(base, result.node_to_community,
                                                           result.num_communities, resolution);
    return result;
}

/**
 * @brief Convenience wrapper running the Louvain community detection engine.
 */
template <typename WeightType = void>
[[nodiscard]] CommunityResult louvain_community(const CSRGraph<WeightType>& graph,
                                                double resolution = 1.0,
                                                std::size_t max_iterations = 20) {
    return detect_communities(graph, CommunityMethod::Louvain, resolution, max_iterations);
}

/**
 * @brief Convenience wrapper running the Leiden community detection engine.
 */
template <typename WeightType = void>
[[nodiscard]] CommunityResult leiden_community(const CSRGraph<WeightType>& graph,
                                               double resolution = 1.0,
                                               std::size_t max_iterations = 20) {
    return detect_communities(graph, CommunityMethod::Leiden, resolution, max_iterations);
}

} // namespace algoat::graph

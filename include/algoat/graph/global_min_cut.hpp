/**
 * @file global_min_cut.hpp
 * @brief Deterministic Global Minimum Cut engine implementing Stoer & Wagner (JACM 1997) with
 * Nagamochi-Ono-Ibaraki exact multi-contraction over static undirected CSR graphs.
 *
 * Implements:
 * 1. Flow-free deterministic Stoer-Wagner Maximum Adjacency Search (MAS) using Algoat's
 *    64-byte cache-aligned indexed 4-ary heap (`DAryHeap<4>`) adapted via a zero-overhead,
 *    UB-free order-reversing key codec (preserving AVX2 SIMD reductions for float/double).
 * 2. Zero-reallocation vertex contraction via double-buffered ("ping-pong") 64-byte aligned
 *    flat CSR buffers and dense active vertex index remapping `[0, active_v)`.
 * 3. Exact Nagamochi-Ono-Ibaraki (CAPFOREST) multi-edge contraction (`key[v] >= best_cut`)
 *    for integral edge weights, shrinking both vertex and edge counts monotonically across phases.
 * 4. O(V + E) upfront validation, symmetry checking, overflow guarding, disconnected-graph
 *    early termination, and O(V alpha(V)) partition reconstruction from a contraction merge log.
 */

#pragma once

#include "algoat/graph/csr_graph.hpp"
#include "algoat/graph/d_ary_heap.hpp"
#include "algoat/graph/disjoint_set.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace algoat::graph {

/**
 * @struct GlobalMinCutResult
 * @brief Output container holding the global minimum cut weight and the induced vertex bipartition.
 */
template <typename WeightType = int64_t> struct GlobalMinCutResult {
    WeightType min_cut_weight{0};
    std::vector<std::size_t> partition_s; // Vertices in subset S (sorted ascending)
    std::vector<std::size_t> partition_t; // Vertices in subset V \ S (sorted ascending)
};

namespace detail {

inline constexpr VertexId kMinCutInvalidVertex = std::numeric_limits<VertexId>::max();

template <typename T>
concept MinCutWeight =
    std::same_as<T, std::remove_cv_t<T>> && (std::integral<T> || std::floating_point<T>) &&
    !std::same_as<T, bool> && !std::same_as<T, char> && !std::same_as<T, signed char> &&
    !std::same_as<T, unsigned char> && !std::same_as<T, wchar_t> && !std::same_as<T, char8_t> &&
    !std::same_as<T, char16_t> && !std::same_as<T, char32_t>;

template <typename WeightType>
using AlignedWeightVector = std::vector<WeightType, AlignedAllocator<WeightType, 64>>;

/**
 * @struct MaxKeyCodec
 * @brief Order-reversing bijection adapting DAryHeap<4> (min-heap) into a max-heap without
 * signed-negation UB or unsigned underflow, preserving native float/double AVX2 SIMD paths.
 */
template <typename WeightType> struct MaxKeyCodec {
    static constexpr bool kIsFloat = std::floating_point<WeightType>;
    static constexpr bool kIsSignedInt = std::signed_integral<WeightType>;

    using HeapKey = typename std::conditional_t<kIsSignedInt, std::make_unsigned<WeightType>,
                                                std::type_identity<WeightType>>::type;

    [[nodiscard]] static constexpr HeapKey encode(WeightType w) noexcept {
        if constexpr (kIsFloat) {
            return -w;
        } else if constexpr (kIsSignedInt) {
            constexpr HeapKey kSignBit = HeapKey{1} << (sizeof(WeightType) * 8U - 1U);
            constexpr HeapKey kFlipMask = static_cast<HeapKey>(~kSignBit);
            return static_cast<HeapKey>(static_cast<HeapKey>(w) ^ kFlipMask);
        } else {
            return static_cast<HeapKey>(~w);
        }
    }
};

template <typename WeightType> inline void validate_edge_weight(WeightType w) {
    if constexpr (std::floating_point<WeightType>) {
        if (!std::isfinite(w) || w < WeightType{0}) {
            throw std::invalid_argument(
                "global_min_cut: edge weights must be finite and non-negative");
        }
    } else if constexpr (std::signed_integral<WeightType>) {
        if (w < WeightType{0}) {
            throw std::invalid_argument("global_min_cut: edge weights must be non-negative");
        }
    }
}

template <typename WeightType, typename GraphWeightType>
inline void validate_global_min_cut_inputs(const CSRGraph<GraphWeightType>& graph,
                                           std::span<const WeightType> edge_weights) {
    if (graph.is_directed()) {
        throw std::invalid_argument("global_min_cut: requires an undirected CSRGraph");
    }

    const std::size_t num_v = static_cast<std::size_t>(graph.num_vertices());
    if (num_v < 2U) {
        throw std::invalid_argument("global_min_cut: graph must have at least 2 vertices");
    }
    if (num_v > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("global_min_cut: num_vertices exceeds maximum indexable size");
    }

    const std::size_t num_e = static_cast<std::size_t>(graph.num_edges());
    if (edge_weights.size() != num_e) {
        throw std::invalid_argument(
            "global_min_cut: edge_weights size must match graph.num_edges()");
    }

    for (const WeightType w : edge_weights) {
        validate_edge_weight(w);
    }

    const EdgeIndex* row_ptr = graph.row_ptr_data();
    const VertexId* col_idx = graph.col_idx_data();
    std::vector<EdgeIndex> rev_cursor(num_v);
    for (std::size_t v = 0; v < num_v; ++v) {
        rev_cursor[v] = row_ptr[v];
    }

    WeightType total_weight{0};
    constexpr WeightType kMaxWeight = std::numeric_limits<WeightType>::max();

    for (std::size_t u = 0; u < num_v; ++u) {
        const EdgeIndex start = row_ptr[u];
        const EdgeIndex end = row_ptr[u + 1U];
        for (EdgeIndex e = start; e < end; ++e) {
            const VertexId v = col_idx[e];
            if (static_cast<std::size_t>(v) <= u) {
                continue;
            }
            const EdgeIndex rev_e = rev_cursor[v];
            if (rev_e >= row_ptr[static_cast<std::size_t>(v) + 1U] ||
                col_idx[rev_e] != static_cast<VertexId>(u)) {
                throw std::invalid_argument(
                    "global_min_cut: undirected CSRGraph adjacency lists must be symmetric");
            }
            const WeightType w = edge_weights[static_cast<std::size_t>(e)];
            const WeightType w_rev = edge_weights[static_cast<std::size_t>(rev_e)];
            if (w != w_rev) {
                throw std::invalid_argument(
                    "global_min_cut: edge_weights must be symmetric for undirected CSRGraph");
            }
            rev_cursor[v] = rev_e + 1U;

            if constexpr (std::integral<WeightType>) {
                if (w > kMaxWeight - total_weight) {
                    throw std::overflow_error(
                        "global_min_cut: sum of undirected edge weights overflows WeightType");
                }
                total_weight += w;
            } else {
                total_weight += w;
                if (!std::isfinite(total_weight) || total_weight > kMaxWeight / WeightType{2}) {
                    throw std::overflow_error(
                        "global_min_cut: sum of undirected edge weights overflows WeightType");
                }
            }
        }
    }

    for (std::size_t v = 0; v < num_v; ++v) {
        const EdgeIndex rev_e = rev_cursor[v];
        if (rev_e < row_ptr[v + 1U] && static_cast<std::size_t>(col_idx[rev_e]) < v) {
            throw std::invalid_argument(
                "global_min_cut: undirected CSRGraph adjacency lists must be symmetric");
        }
    }
}

template <typename WeightType>
[[nodiscard]] inline GlobalMinCutResult<WeightType>
make_singleton_cut(std::size_t num_v, std::size_t single_vertex, WeightType cut_weight) {
    GlobalMinCutResult<WeightType> res;
    res.min_cut_weight = cut_weight;
    res.partition_s.reserve(1U);
    res.partition_s.push_back(single_vertex);
    res.partition_t.reserve(num_v - 1U);
    for (std::size_t v = 0; v < num_v; ++v) {
        if (v != single_vertex) {
            res.partition_t.push_back(v);
        }
    }
    return res;
}

template <typename WeightType>
[[nodiscard]] inline GlobalMinCutResult<WeightType>
build_partition_from_flags(std::span<const uint8_t> in_s_flag, std::size_t s_count,
                           WeightType cut_weight) {
    const std::size_t num_v = in_s_flag.size();
    GlobalMinCutResult<WeightType> res;
    res.min_cut_weight = cut_weight;
    res.partition_s.reserve(s_count);
    res.partition_t.reserve(num_v - s_count);
    for (std::size_t v = 0; v < num_v; ++v) {
        if (in_s_flag[v] != 0U) {
            res.partition_s.push_back(v);
        } else {
            res.partition_t.push_back(v);
        }
    }
    return res;
}

template <typename WeightType> struct PositiveCSRInit {
    AlignedEdgeVector row_ptr;
    AlignedVertexVector col_idx;
    AlignedWeightVector<WeightType> weights;
    std::size_t min_deg_vertex{0};
    WeightType min_deg_weight{0};
};

template <typename WeightType, typename GraphWeightType>
[[nodiscard]] inline PositiveCSRInit<WeightType>
build_positive_csr(const CSRGraph<GraphWeightType>& graph,
                   std::span<const WeightType> edge_weights) {
    const std::size_t num_v = static_cast<std::size_t>(graph.num_vertices());
    const EdgeIndex* src_row_ptr = graph.row_ptr_data();
    const VertexId* src_col_idx = graph.col_idx_data();

    PositiveCSRInit<WeightType> init;
    init.row_ptr.assign(num_v + 1U, 0U);
    init.min_deg_weight = std::numeric_limits<WeightType>::max();

    for (std::size_t u = 0; u < num_v; ++u) {
        EdgeIndex deg_cnt = 0U;
        WeightType w_sum{0};
        for (EdgeIndex e = src_row_ptr[u]; e < src_row_ptr[u + 1U]; ++e) {
            const VertexId v = src_col_idx[e];
            const WeightType w = edge_weights[static_cast<std::size_t>(e)];
            if (static_cast<std::size_t>(v) != u && w > WeightType{0}) {
                ++deg_cnt;
                w_sum += w;
            }
        }
        init.row_ptr[u + 1U] = init.row_ptr[u] + deg_cnt;
        if (w_sum < init.min_deg_weight) {
            init.min_deg_weight = w_sum;
            init.min_deg_vertex = u;
        }
    }

    if (init.min_deg_weight == WeightType{0}) {
        return init;
    }

    const std::size_t pos_edges = static_cast<std::size_t>(init.row_ptr[num_v]);
    init.col_idx.resize(pos_edges);
    init.weights.resize(pos_edges);

    std::size_t write_pos = 0U;
    for (std::size_t u = 0; u < num_v; ++u) {
        for (EdgeIndex e = src_row_ptr[u]; e < src_row_ptr[u + 1U]; ++e) {
            const VertexId v = src_col_idx[e];
            const WeightType w = edge_weights[static_cast<std::size_t>(e)];
            if (static_cast<std::size_t>(v) != u && w > WeightType{0}) {
                init.col_idx[write_pos] = v;
                init.weights[write_pos] = w;
                ++write_pos;
            }
        }
    }
    return init;
}

[[nodiscard]] inline std::size_t find_reachable_from_zero(const AlignedEdgeVector& row_ptr,
                                                          const AlignedVertexVector& col_idx,
                                                          std::vector<uint8_t>& vertex_flag,
                                                          std::vector<VertexId>& vertex_scratch) {
    std::size_t q_head = 0U;
    std::size_t q_tail = 0U;
    vertex_flag[0] = 1U;
    vertex_scratch[q_tail++] = 0U;
    while (q_head < q_tail) {
        const VertexId u = vertex_scratch[q_head++];
        const EdgeIndex end = row_ptr[static_cast<std::size_t>(u) + 1U];
        for (EdgeIndex e = row_ptr[u]; e < end; ++e) {
            const VertexId v = col_idx[static_cast<std::size_t>(e)];
            if (vertex_flag[v] == 0U) {
                vertex_flag[v] = 1U;
                vertex_scratch[q_tail++] = v;
            }
        }
    }
    return q_tail;
}

[[nodiscard]] inline VertexId phase_dsu_find(std::vector<VertexId>& parent, VertexId x) noexcept {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

inline void phase_dsu_unite(std::vector<VertexId>& parent, VertexId a, VertexId b) noexcept {
    const VertexId ra = phase_dsu_find(parent, a);
    const VertexId rb = phase_dsu_find(parent, b);
    if (ra != rb) {
        if (ra < rb) {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

template <typename WeightType> struct MasPhaseOutcome {
    VertexId s{0};
    VertexId t{0};
    WeightType cut_of_phase{0};
};

template <typename WeightType>
[[nodiscard]] inline MasPhaseOutcome<WeightType>
run_mas_phase(VertexId active_v, WeightType best_cut, const AlignedEdgeVector& row_ptr,
              const AlignedVertexVector& col_idx, const AlignedWeightVector<WeightType>& weights,
              DAryHeap<4, typename MaxKeyCodec<WeightType>::HeapKey, VertexId>& heap,
              AlignedWeightVector<WeightType>& key, std::vector<VertexId>& phase_parent) {
    using Codec = MaxKeyCodec<WeightType>;
    constexpr typename Codec::HeapKey kEncodedZero = Codec::encode(WeightType{0});

    heap.reset(active_v);
    phase_parent[0] = 0U;
    key[0] = WeightType{0};
    for (VertexId v = 1U; v < active_v; ++v) {
        phase_parent[v] = v;
        key[v] = WeightType{0};
        heap.push(v, kEncodedZero);
    }

    auto relax_edge = [&](VertexId u, VertexId v, WeightType w) {
        key[v] += w;
        heap.decrease_key(v, Codec::encode(key[v]));
        if constexpr (std::integral<WeightType>) {
            if (key[v] >= best_cut) {
                phase_dsu_unite(phase_parent, u, v);
            }
        }
    };

    for (EdgeIndex e = row_ptr[0]; e < row_ptr[1]; ++e) {
        relax_edge(0U, col_idx[static_cast<std::size_t>(e)], weights[static_cast<std::size_t>(e)]);
    }

    VertexId prev = 0U;
    VertexId last = 0U;
    while (!heap.empty()) {
        const auto [u, encoded_key] = heap.pop();
        (void)encoded_key;
        prev = last;
        last = u;
        if (heap.empty()) {
            break;
        }
        const EdgeIndex end = row_ptr[static_cast<std::size_t>(u) + 1U];
        for (EdgeIndex e = row_ptr[u]; e < end; ++e) {
            const VertexId v = col_idx[static_cast<std::size_t>(e)];
            if (heap.contains(v)) {
                relax_edge(u, v, weights[static_cast<std::size_t>(e)]);
            }
        }
    }

    return MasPhaseOutcome<WeightType>{prev, last, key[last]};
}

template <typename WeightType> struct MinCutBestState {
    WeightType weight{0};
    VertexId rep{0};
    std::size_t merge_idx{0};
};

template <typename WeightType>
[[nodiscard]] inline VertexId contract_active_graph(
    VertexId active_v, std::vector<VertexId>& phase_parent, std::vector<VertexId>& orig_rep,
    std::vector<VertexId>& next_orig_rep, std::vector<VertexId>& active_remap,
    std::vector<VertexId>& group_head, std::vector<VertexId>& group_next,
    std::vector<uint32_t>& mark, std::vector<EdgeIndex>& edge_slot, uint32_t& stamp,
    std::vector<std::pair<VertexId, VertexId>>& merges, const AlignedEdgeVector& row_ptr_a,
    const AlignedVertexVector& col_idx_a, const AlignedWeightVector<WeightType>& weights_a,
    AlignedEdgeVector& row_ptr_b, AlignedVertexVector& col_idx_b,
    AlignedWeightVector<WeightType>& weights_b, MinCutBestState<WeightType>& best) {
    VertexId next_active_v = 0U;
    for (VertexId u = 0U; u < active_v; ++u) {
        if (phase_dsu_find(phase_parent, u) == u) {
            const VertexId new_id = next_active_v++;
            active_remap[u] = new_id;
            next_orig_rep[new_id] = orig_rep[u];
            group_head[new_id] = kMinCutInvalidVertex;
        }
    }
    for (VertexId u = 0U; u < active_v; ++u) {
        const VertexId r = phase_dsu_find(phase_parent, u);
        if (r != u) {
            active_remap[u] = active_remap[r];
            merges.emplace_back(orig_rep[r], orig_rep[u]);
        }
    }

    if (next_active_v <= 1U) {
        return next_active_v;
    }

    for (VertexId u = 0U; u < active_v; ++u) {
        const VertexId g = active_remap[u];
        group_next[u] = group_head[g];
        group_head[g] = u;
    }

    EdgeIndex next_write = 0U;
    for (VertexId new_u = 0U; new_u < next_active_v; ++new_u) {
        row_ptr_b[new_u] = next_write;
        ++stamp;
        if (stamp == 0U) {
            std::fill(mark.begin(), mark.begin() + static_cast<std::ptrdiff_t>(next_active_v), 0U);
            stamp = 1U;
        }

        WeightType deg_u{0};
        for (VertexId u = group_head[new_u]; u != kMinCutInvalidVertex; u = group_next[u]) {
            const EdgeIndex end = row_ptr_a[static_cast<std::size_t>(u) + 1U];
            for (EdgeIndex e = row_ptr_a[u]; e < end; ++e) {
                const VertexId new_v = active_remap[col_idx_a[static_cast<std::size_t>(e)]];
                if (new_v == new_u) {
                    continue;
                }
                const WeightType w = weights_a[static_cast<std::size_t>(e)];
                deg_u += w;
                if (mark[new_v] != stamp) {
                    mark[new_v] = stamp;
                    edge_slot[new_v] = next_write;
                    col_idx_b[static_cast<std::size_t>(next_write)] = new_v;
                    weights_b[static_cast<std::size_t>(next_write)] = w;
                    ++next_write;
                } else {
                    weights_b[static_cast<std::size_t>(edge_slot[new_v])] += w;
                }
            }
        }

        if (deg_u < best.weight) {
            best.weight = deg_u;
            best.rep = next_orig_rep[new_u];
            best.merge_idx = merges.size();
        }
    }
    row_ptr_b[next_active_v] = next_write;
    return next_active_v;
}

} // namespace detail

/**
 * @brief Computes the exact global minimum cut of an undirected, non-negatively weighted CSR graph.
 *
 * Executes deterministic Stoer & Wagner (1997) Maximum Adjacency Search phases over a 64-byte
 * cache-aligned indexed 4-ary heap (`DAryHeap<4>`) with zero-reallocation double-buffered CSR
 * contraction and dense active index remapping.
 *
 * @tparam WeightType Edge weight arithmetic type (integral or floating-point, excluding `bool` and
 * character types).
 * @tparam GraphWeightType Weight parameter of the input `CSRGraph` (`void` for unweighted graphs).
 * @param graph Undirected input CSR graph with at least 2 vertices.
 * @param edge_weights Symmetric non-negative finite edge weights aligned with `graph`'s CSR slots.
 * @return GlobalMinCutResult containing the minimum cut weight and sorted non-empty bipartition
 * `(partition_s, partition_t)`.
 * @throws std::invalid_argument if `graph` is directed, has fewer than 2 vertices, has mismatched
 * or asymmetric `edge_weights`, or contains negative/non-finite weights.
 * @throws std::length_error if `graph.num_vertices()` exceeds `INT32_MAX`.
 * @throws std::overflow_error if the total sum of undirected edge weights overflows `WeightType`.
 */
template <detail::MinCutWeight WeightType = int64_t, typename GraphWeightType = void>
[[nodiscard]] inline GlobalMinCutResult<WeightType>
global_min_cut(const CSRGraph<GraphWeightType>& graph, std::span<const WeightType> edge_weights) {
    detail::validate_global_min_cut_inputs(graph, edge_weights);

    const std::size_t num_v = static_cast<std::size_t>(graph.num_vertices());
    auto init = detail::build_positive_csr(graph, edge_weights);
    if (init.min_deg_weight == WeightType{0}) {
        return detail::make_singleton_cut<WeightType>(num_v, init.min_deg_vertex, WeightType{0});
    }

    // Reused as BFS visited flag upfront and as partition_s membership flag during reconstruction.
    std::vector<uint8_t> vertex_flag(num_v, 0U);
    // Reused as BFS queue upfront and as contraction bucket heads (`group_head`) in phases.
    std::vector<VertexId> vertex_scratch(num_v);

    const std::size_t reachable =
        detail::find_reachable_from_zero(init.row_ptr, init.col_idx, vertex_flag, vertex_scratch);
    if (reachable < num_v) {
        return detail::build_partition_from_flags<WeightType>(vertex_flag, reachable,
                                                              WeightType{0});
    }

    if (num_v == 2U) {
        return detail::make_singleton_cut<WeightType>(2U, 0U, init.min_deg_weight);
    }

    // Pre-allocate all contraction and MAS working storage once (zero reallocations inside loop).
    detail::AlignedEdgeVector row_ptr_a = std::move(init.row_ptr);
    detail::AlignedVertexVector col_idx_a = std::move(init.col_idx);
    detail::AlignedWeightVector<WeightType> weights_a = std::move(init.weights);

    const std::size_t pos_edges = col_idx_a.size();
    detail::AlignedEdgeVector row_ptr_b(num_v + 1U, 0U);
    detail::AlignedVertexVector col_idx_b(pos_edges);
    detail::AlignedWeightVector<WeightType> weights_b(pos_edges);

    using HeapKey = typename detail::MaxKeyCodec<WeightType>::HeapKey;
    DAryHeap<4, HeapKey, VertexId> heap(num_v);

    detail::AlignedWeightVector<WeightType> key(num_v, WeightType{0});
    std::vector<VertexId> orig_rep(num_v);
    std::iota(orig_rep.begin(), orig_rep.end(), VertexId{0});
    std::vector<VertexId> next_orig_rep(num_v);
    std::vector<VertexId> active_remap(num_v);
    std::vector<VertexId> group_next(num_v);
    std::vector<uint32_t> mark(num_v, 0U);
    std::vector<EdgeIndex> edge_slot(num_v, 0U);
    std::vector<VertexId> phase_parent(num_v);

    std::vector<std::pair<VertexId, VertexId>> merges;
    merges.reserve(num_v - 1U);

    detail::MinCutBestState<WeightType> best{init.min_deg_weight,
                                             static_cast<VertexId>(init.min_deg_vertex), 0U};

    VertexId active_v = static_cast<VertexId>(num_v);
    uint32_t stamp = 0U;

    while (active_v > 1U && best.weight > WeightType{0}) {
        const auto phase = detail::run_mas_phase<WeightType>(
            active_v, best.weight, row_ptr_a, col_idx_a, weights_a, heap, key, phase_parent);

        if (phase.cut_of_phase < best.weight) {
            best.weight = phase.cut_of_phase;
            best.rep = orig_rep[phase.t];
            best.merge_idx = merges.size();
            if (best.weight == WeightType{0}) {
                break;
            }
        }

        detail::phase_dsu_unite(phase_parent, phase.s, phase.t);

        const VertexId next_active_v = detail::contract_active_graph<WeightType>(
            active_v, phase_parent, orig_rep, next_orig_rep, active_remap, vertex_scratch,
            group_next, mark, edge_slot, stamp, merges, row_ptr_a, col_idx_a, weights_a, row_ptr_b,
            col_idx_b, weights_b, best);
        if (next_active_v <= 1U) {
            break;
        }

        std::swap(row_ptr_a, row_ptr_b);
        std::swap(col_idx_a, col_idx_b);
        std::swap(weights_a, weights_b);
        std::swap(orig_rep, next_orig_rep);
        active_v = next_active_v;
    }

    // Reconstruct optimal bipartition once in O(V alpha(V)) by replaying recorded merges.
    DisjointSetUnion dsu(num_v);
    for (std::size_t i = 0; i < best.merge_idx; ++i) {
        dsu.unite(merges[i].first, merges[i].second);
    }

    const VertexId s_root = dsu.find(best.rep);
    std::size_t s_count = 0U;
    for (std::size_t v = 0; v < num_v; ++v) {
        const uint8_t is_s = (dsu.find(static_cast<VertexId>(v)) == s_root) ? 1U : 0U;
        vertex_flag[v] = is_s;
        s_count += is_s;
    }

    WeightType final_weight = best.weight;
    if constexpr (std::floating_point<WeightType>) {
        // Recompute directly on original edges to eliminate accumulated multi-phase rounding drift.
        const EdgeIndex* src_row_ptr = graph.row_ptr_data();
        const VertexId* src_col_idx = graph.col_idx_data();
        WeightType exact_cut{0};
        for (std::size_t u = 0; u < num_v; ++u) {
            if (vertex_flag[u] == 0U) {
                continue;
            }
            for (EdgeIndex e = src_row_ptr[u]; e < src_row_ptr[u + 1U]; ++e) {
                if (vertex_flag[static_cast<std::size_t>(src_col_idx[e])] == 0U) {
                    exact_cut += edge_weights[static_cast<std::size_t>(e)];
                }
            }
        }
        final_weight = exact_cut;
    }

    return detail::build_partition_from_flags<WeightType>(vertex_flag, s_count, final_weight);
}

} // namespace algoat::graph

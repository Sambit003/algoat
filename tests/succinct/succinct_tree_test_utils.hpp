#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace algoat::succinct::test_utils {

inline constexpr std::size_t kOracleNone = std::numeric_limits<std::size_t>::max();

/// \brief Iterative pointer-tree / flat-array oracle with O(N) HLD LCA preprocessing.
struct PointerTreeOracle {
    static constexpr std::size_t npos = kOracleNone;

    std::size_t n{0};
    // Nodes indexed by 0-based DFS preorder ID [0, n)
    std::vector<std::size_t> parent;
    std::vector<std::size_t> first_child;
    std::vector<std::size_t> last_child;
    std::vector<std::size_t> next_sibling;
    std::vector<std::size_t> degree;
    std::vector<std::size_t> depth;
    std::vector<std::size_t> subtree_size;
    std::vector<std::size_t> bp_open_pos;
    std::vector<std::size_t> bp_close_pos;

    // BFS ordering for LOUDS equivalence
    std::vector<std::size_t> dfs_to_bfs;
    std::vector<std::size_t> bfs_to_dfs;
    std::vector<std::size_t> bfs_degrees;

    // Iterative HLD arrays for O(log N) LCA in O(N) space
    std::vector<std::size_t> heavy_child;
    std::vector<std::size_t> chain_head;

    static PointerTreeOracle from_bp(std::string_view bp) {
        PointerTreeOracle oracle;
        oracle.n = bp.size() / 2U;
        const std::size_t n = oracle.n;
        if (n == 0) {
            return oracle;
        }

        oracle.parent.assign(n, npos);
        oracle.first_child.assign(n, npos);
        oracle.last_child.assign(n, npos);
        oracle.next_sibling.assign(n, npos);
        oracle.degree.assign(n, 0U);
        oracle.depth.assign(n, 0U);
        oracle.subtree_size.assign(n, 0U);
        oracle.bp_open_pos.assign(n, npos);
        oracle.bp_close_pos.assign(n, npos);

        std::vector<std::size_t> stk;
        stk.reserve(n);
        std::size_t next_id = 0;

        for (std::size_t i = 0; i < bp.size(); ++i) {
            if (bp[i] == '(') {
                const std::size_t u = next_id++;
                oracle.bp_open_pos[u] = i;
                oracle.depth[u] = stk.size();
                if (!stk.empty()) {
                    const std::size_t p = stk.back();
                    oracle.parent[u] = p;
                    if (oracle.first_child[p] == npos) {
                        oracle.first_child[p] = u;
                    } else {
                        oracle.next_sibling[oracle.last_child[p]] = u;
                    }
                    oracle.last_child[p] = u;
                    ++oracle.degree[p];
                }
                stk.push_back(u);
            } else {
                const std::size_t u = stk.back();
                stk.pop_back();
                oracle.bp_close_pos[u] = i;
                oracle.subtree_size[u] += 1U;
                if (!stk.empty()) {
                    oracle.subtree_size[stk.back()] += oracle.subtree_size[u];
                }
            }
        }

        // BFS pass for LOUDS degrees & DFS <-> BFS bijection
        oracle.dfs_to_bfs.assign(n, npos);
        oracle.bfs_to_dfs.reserve(n);
        oracle.bfs_degrees.reserve(n);
        oracle.dfs_to_bfs[0] = 0;
        oracle.bfs_to_dfs.push_back(0);
        for (std::size_t head = 0; head < oracle.bfs_to_dfs.size(); ++head) {
            const std::size_t u = oracle.bfs_to_dfs[head];
            oracle.bfs_degrees.push_back(oracle.degree[u]);
            for (std::size_t c = oracle.first_child[u]; c != npos; c = oracle.next_sibling[c]) {
                oracle.dfs_to_bfs[c] = oracle.bfs_to_dfs.size();
                oracle.bfs_to_dfs.push_back(c);
            }
        }

        // Iterative Heavy-Light Decomposition (nodes are already in DFS preorder 0..n-1)
        oracle.heavy_child.assign(n, npos);
        for (std::size_t u = 0; u < n; ++u) {
            std::size_t best_c = npos;
            std::size_t best_sz = 0;
            for (std::size_t c = oracle.first_child[u]; c != npos; c = oracle.next_sibling[c]) {
                if (oracle.subtree_size[c] > best_sz) {
                    best_sz = oracle.subtree_size[c];
                    best_c = c;
                }
            }
            oracle.heavy_child[u] = best_c;
        }
        oracle.chain_head.assign(n, 0U);
        for (std::size_t u = 1; u < n; ++u) {
            const std::size_t p = oracle.parent[u];
            oracle.chain_head[u] = (oracle.heavy_child[p] == u) ? oracle.chain_head[p] : u;
        }

        return oracle;
    }

    [[nodiscard]] std::size_t lca(std::size_t u, std::size_t v) const noexcept {
        while (chain_head[u] != chain_head[v]) {
            if (depth[chain_head[u]] < depth[chain_head[v]]) {
                std::swap(u, v);
            }
            u = parent[chain_head[u]];
        }
        return (depth[u] <= depth[v]) ? u : v;
    }
};

/// \brief Serializes a child-sibling adjacency tree into an Euler-tour BP string iteratively.
inline std::string serialize_bp_iterative(const std::vector<std::size_t>& first_child,
                                          const std::vector<std::size_t>& next_sibling) {
    const std::size_t n = first_child.size();
    if (n == 0) {
        return {};
    }
    std::string bp;
    bp.reserve(2U * n);
    std::vector<std::pair<std::size_t, std::size_t>> stk;
    stk.reserve(n);
    stk.emplace_back(0U, first_child[0]);
    bp.push_back('(');
    while (!stk.empty()) {
        if (stk.back().second != kOracleNone) {
            const std::size_t c = stk.back().second;
            stk.back().second = next_sibling[c];
            bp.push_back('(');
            stk.emplace_back(c, first_child[c]);
        } else {
            stk.pop_back();
            bp.push_back(')');
        }
    }
    return bp;
}

/// \brief Builds a valid BP string of N = raw_parents.size() + 1 nodes from arbitrary parent seeds.
inline std::string build_bp_from_parents(const std::vector<uint32_t>& raw_parents) {
    const std::size_t n = raw_parents.size() + 1U;
    std::vector<std::size_t> first_child(n, kOracleNone);
    std::vector<std::size_t> last_child(n, kOracleNone);
    std::vector<std::size_t> next_sibling(n, kOracleNone);

    for (std::size_t v = 1; v < n; ++v) {
        const std::size_t p = static_cast<std::size_t>(raw_parents[v - 1U]) % v;
        if (first_child[p] == kOracleNone) {
            first_child[p] = v;
        } else {
            next_sibling[last_child[p]] = v;
        }
        last_child[p] = v;
    }
    return serialize_bp_iterative(first_child, next_sibling);
}

/// \brief Exact O(N) uniform random N-node ordered tree via Raney's Cycle Lemma.
inline std::string generate_uniform_random_bp(std::size_t n, std::mt19937_64& rng,
                                              std::vector<char>& scratch) {
    if (n == 0) {
        return {};
    }
    if (n == 1) {
        return "()";
    }
    const std::size_t m = n - 1U;
    const std::size_t len = (2U * m) + 1U;
    scratch.resize(len);
    std::fill_n(scratch.begin(), m, '(');
    std::fill_n(scratch.begin() + static_cast<std::ptrdiff_t>(m), m + 1U, ')');
    for (std::size_t i = len - 1U; i > 0; --i) {
        const std::size_t j = rng() % (i + 1U);
        std::swap(scratch[i], scratch[j]);
    }

    int64_t sum = 0;
    int64_t min_sum = 0;
    std::size_t min_pos = 0;
    for (std::size_t i = 0; i < len; ++i) {
        sum += (scratch[i] == '(') ? 1 : -1;
        if (sum < min_sum) { // strict '<' selects leftmost minimum
            min_sum = sum;
            min_pos = i + 1U;
        }
    }
    const std::size_t start = (min_pos == len) ? 0U : min_pos;

    std::string bp;
    bp.resize(2U * n);
    bp[0] = '(';
    for (std::size_t j = 0; j < 2U * m; ++j) {
        bp[j + 1U] = scratch[(start + j) % len];
    }
    bp[(2U * n) - 1U] = ')';
    return bp;
}

/// \brief Generates an N-node Barabasi-Albert preferential attachment tree in O(N) time.
inline std::string generate_barabasi_albert_bp(std::size_t n, std::mt19937_64& rng) {
    if (n == 0) {
        return {};
    }
    if (n == 1) {
        return "()";
    }
    std::vector<std::size_t> first_child(n, kOracleNone);
    std::vector<std::size_t> last_child(n, kOracleNone);
    std::vector<std::size_t> next_sibling(n, kOracleNone);

    std::vector<std::size_t> stubs;
    stubs.reserve(2U * n);
    stubs.push_back(0U);
    for (std::size_t v = 1; v < n; ++v) {
        const std::size_t p = stubs[rng() % stubs.size()];
        if (first_child[p] == kOracleNone) {
            first_child[p] = v;
        } else {
            next_sibling[last_child[p]] = v;
        }
        last_child[p] = v;
        stubs.push_back(p);
        stubs.push_back(v);
    }
    return serialize_bp_iterative(first_child, next_sibling);
}

} // namespace algoat::succinct::test_utils

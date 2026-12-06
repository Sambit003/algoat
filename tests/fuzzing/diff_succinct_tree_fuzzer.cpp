#include "../succinct/succinct_tree_test_utils.hpp"
#include "algoat/succinct/succinct_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using algoat::succinct::BPTree;
using algoat::succinct::LOUDSTree;
using algoat::succinct::test_utils::build_bp_from_parents;
using algoat::succinct::test_utils::PointerTreeOracle;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size == 0) {
        return 0;
    }

    const uint8_t mode = data[0] & 3U;
    const uint8_t* payload = data + 1;
    const std::size_t payload_size = size - 1U;

    // Mode 0: Fuzz raw BP validation and out-of-range resilience
    if (mode == 0) {
        std::string_view raw(reinterpret_cast<const char*>(payload), payload_size);
        try {
            BPTree tree{raw};
            const std::size_t n = tree.node_count();
            if (tree.parent(n) != BPTree::npos || tree.subtree_size(n) != 0U ||
                tree.lca(n, 0) != BPTree::npos || tree.find_close(2U * n) != BPTree::npos ||
                tree.find_open(2U * n) != BPTree::npos) {
                __builtin_trap();
            }
        } catch (const std::invalid_argument&) {
        }
        return 0;
    }

    // Mode 1: Fuzz raw LOUDS degree validation and out-of-range resilience
    if (mode == 1) {
        const std::size_t n = std::min<std::size_t>(payload_size, 2048U);
        std::vector<std::size_t> degrees(n);
        for (std::size_t i = 0; i < n; ++i) {
            degrees[i] = static_cast<std::size_t>(payload[i]);
        }
        try {
            LOUDSTree tree{std::span<const std::size_t>{degrees}};
            if (tree.node_count() != n || tree.parent(n) != LOUDSTree::npos ||
                tree.first_child(n) != LOUDSTree::npos || tree.next_sibling(n) != LOUDSTree::npos ||
                tree.degree(n) != 0U) {
                __builtin_trap();
            }
        } catch (const std::invalid_argument&) {
        }
        return 0;
    }

    // Mode 2 & 3: Differential equivalence against PointerTreeOracle on valid trees
    // (Mode 3 scales up to multi-superblock trees > 16384 bits to stress rmM-tree + sparse table)
    const std::size_t max_nodes = (mode == 3) ? 10'000U : 256U;
    std::size_t n = 1U;
    if (payload_size >= 2U) {
        uint16_t raw_n = 0;
        std::memcpy(&raw_n, payload, sizeof(uint16_t));
        n = 1U + (static_cast<std::size_t>(raw_n) % max_nodes);
    }

    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < payload_size; ++i) {
        state ^=
            static_cast<uint64_t>(payload[i]) + 0x9E3779B97F4A7C15ULL + (state << 6) + (state >> 2);
    }
    auto next_rand = [&]() noexcept -> uint64_t {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    std::vector<uint32_t> raw_parents(n - 1U);
    for (std::size_t i = 0; i + 1U < n; ++i) {
        raw_parents[i] = (i < payload_size) ? static_cast<uint32_t>(payload[i])
                                            : static_cast<uint32_t>(next_rand());
    }

    const std::string bp = build_bp_from_parents(raw_parents);
    const PointerTreeOracle oracle = PointerTreeOracle::from_bp(bp);
    LOUDSTree louds{std::span<const std::size_t>{oracle.bfs_degrees}};
    BPTree bp_tree{bp};

    if (louds.node_count() != n || bp_tree.node_count() != n) {
        __builtin_trap();
    }

    const std::size_t step = (n > 512U) ? (n / 128U) : 1U;
    for (std::size_t u = 0; u < n; u += step) {
        const std::size_t u_bfs = oracle.dfs_to_bfs[u];
        if (louds.degree(u_bfs) != oracle.degree[u]) {
            __builtin_trap();
        }
        const std::size_t exp_lp = (oracle.parent[u] == PointerTreeOracle::npos)
                                       ? LOUDSTree::npos
                                       : oracle.dfs_to_bfs[oracle.parent[u]];
        const std::size_t exp_lfc = (oracle.first_child[u] == PointerTreeOracle::npos)
                                        ? LOUDSTree::npos
                                        : oracle.dfs_to_bfs[oracle.first_child[u]];
        const std::size_t exp_lns = (oracle.next_sibling[u] == PointerTreeOracle::npos)
                                        ? LOUDSTree::npos
                                        : oracle.dfs_to_bfs[oracle.next_sibling[u]];
        if (louds.parent(u_bfs) != exp_lp || louds.first_child(u_bfs) != exp_lfc ||
            louds.next_sibling(u_bfs) != exp_lns) {
            __builtin_trap();
        }

        if (bp_tree.find_close(oracle.bp_open_pos[u]) != oracle.bp_close_pos[u] ||
            bp_tree.find_open(oracle.bp_close_pos[u]) != oracle.bp_open_pos[u] ||
            bp_tree.parent(u) != oracle.parent[u] ||
            bp_tree.first_child(u) != oracle.first_child[u] ||
            bp_tree.next_sibling(u) != oracle.next_sibling[u] ||
            bp_tree.subtree_size(u) != oracle.subtree_size[u] ||
            bp_tree.depth(u) != oracle.depth[u]) {
            __builtin_trap();
        }
    }

    for (std::size_t k = 0; k < 32U; ++k) {
        const std::size_t u = static_cast<std::size_t>(next_rand() % n);
        const std::size_t v = static_cast<std::size_t>(next_rand() % n);
        if (bp_tree.lca(u, v) != oracle.lca(u, v)) {
            __builtin_trap();
        }
    }

    return 0;
}

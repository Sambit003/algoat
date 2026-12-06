#include "../succinct/succinct_tree_test_utils.hpp"
#include "algoat/succinct/succinct_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using algoat::succinct::BPTree;
using algoat::succinct::LOUDSTree;
using algoat::succinct::test_utils::build_bp_from_parents;
using algoat::succinct::test_utils::PointerTreeOracle;

// ============================================================================
// 1. LOUDSTree Structural & Parent-Child-Sibling Invariants
// ============================================================================

RC_GTEST_PROP(SuccinctTreePBT, LOUDSTreeNavigationInvariants,
              (const std::vector<uint32_t>& raw_parents)) {
    const std::string bp = build_bp_from_parents(raw_parents);
    const PointerTreeOracle oracle = PointerTreeOracle::from_bp(bp);
    const std::size_t n = oracle.n;

    LOUDSTree tree{std::span<const std::size_t>{oracle.bfs_degrees}};
    RC_ASSERT(tree.node_count() == n);
    RC_ASSERT(tree.parent(0) == LOUDSTree::npos);
    RC_ASSERT(tree.next_sibling(0) == LOUDSTree::npos);

    std::size_t total_edges = 0;
    for (std::size_t v = 0; v < n; ++v) {
        const std::size_t d = tree.degree(v);
        RC_ASSERT(d == oracle.bfs_degrees[v]);
        total_edges += d;

        std::size_t count = 0;
        std::size_t child = tree.first_child(v);
        while (child != LOUDSTree::npos) {
            RC_ASSERT(child > v);
            RC_ASSERT(child < n);
            RC_ASSERT(tree.parent(child) == v);
            ++count;
            child = tree.next_sibling(child);
        }
        RC_ASSERT(count == d);
    }
    RC_ASSERT(total_edges == n - 1U);
}

// ============================================================================
// 2. BPTree Matching Involution: find_open(find_close(i)) == i
// ============================================================================

RC_GTEST_PROP(SuccinctTreePBT, BPTreeMatchingInvolution,
              (const std::vector<uint32_t>& raw_parents)) {
    const std::string bp = build_bp_from_parents(raw_parents);
    BPTree tree{bp};
    RC_ASSERT(tree.node_count() == bp.size() / 2U);

    for (std::size_t i = 0; i < bp.size(); ++i) {
        if (bp[i] == '(') {
            const std::size_t j = tree.find_close(i);
            RC_ASSERT(j > i);
            RC_ASSERT(j < bp.size());
            RC_ASSERT(bp[j] == ')');
            RC_ASSERT(tree.find_open(j) == i);
            RC_ASSERT(tree.find_open(i) == BPTree::npos);
        } else {
            const std::size_t i_match = tree.find_open(i);
            RC_ASSERT(i_match < i);
            RC_ASSERT(bp[i_match] == '(');
            RC_ASSERT(tree.find_close(i_match) == i);
            RC_ASSERT(tree.find_close(i) == BPTree::npos);
        }
    }
}

// ============================================================================
// 3. BPTree Subtree Partition, Depth Monotonicity, and LCA Algebraic Laws
// ============================================================================

RC_GTEST_PROP(SuccinctTreePBT, BPTreeSubtreeDepthAndLcaAlgebra,
              (const std::vector<uint32_t>& raw_parents)) {
    const std::string bp = build_bp_from_parents(raw_parents);
    const std::size_t n = bp.size() / 2U;
    BPTree tree{bp};

    RC_ASSERT(tree.parent(0) == BPTree::npos);
    RC_ASSERT(tree.depth(0) == 0U);
    RC_ASSERT(tree.subtree_size(0) == n);

    for (std::size_t v = 0; v < n; ++v) {
        std::size_t child_subtrees = 0;
        for (std::size_t c = tree.first_child(v); c != BPTree::npos; c = tree.next_sibling(c)) {
            RC_ASSERT(tree.parent(c) == v);
            RC_ASSERT(tree.depth(c) == tree.depth(v) + 1U);
            RC_ASSERT(tree.lca(v, c) == v);
            RC_ASSERT(tree.lca(c, v) == v);
            child_subtrees += tree.subtree_size(c);
        }
        RC_ASSERT(tree.subtree_size(v) == 1U + child_subtrees);
        RC_ASSERT(tree.lca(v, v) == v);
        RC_ASSERT(tree.lca(0, v) == 0U);
    }

    const std::size_t step = std::max<std::size_t>(1U, n / 16U);
    for (std::size_t u = 0; u < n; u += step) {
        for (std::size_t v = 0; v < n; v += step) {
            const std::size_t w_uv = tree.lca(u, v);
            const std::size_t w_vu = tree.lca(v, u);
            RC_ASSERT(w_uv == w_vu);
            RC_ASSERT(w_uv < n);
            RC_ASSERT(w_uv <= u && u < w_uv + tree.subtree_size(w_uv));
            RC_ASSERT(w_uv <= v && v < w_uv + tree.subtree_size(w_uv));
            RC_ASSERT(tree.depth(w_uv) <= tree.depth(u));
            RC_ASSERT(tree.depth(w_uv) <= tree.depth(v));
        }
    }
}

// ============================================================================
// 4. Cross-Representation Round-Trip: BP -> LOUDSTree -> BP == Original BP
// ============================================================================

RC_GTEST_PROP(SuccinctTreePBT, CrossRepresentationRoundTrip,
              (const std::vector<uint32_t>& raw_parents)) {
    const std::string bp = build_bp_from_parents(raw_parents);
    const PointerTreeOracle oracle = PointerTreeOracle::from_bp(bp);
    LOUDSTree louds{std::span<const std::size_t>{oracle.bfs_degrees}};

    std::string rebuilt_bp;
    rebuilt_bp.reserve(bp.size());
    std::vector<std::pair<std::size_t, std::size_t>> stk;
    stk.emplace_back(0U, louds.first_child(0U));
    rebuilt_bp.push_back('(');
    while (!stk.empty()) {
        if (stk.back().second != LOUDSTree::npos) {
            const std::size_t c = stk.back().second;
            stk.back().second = louds.next_sibling(c);
            rebuilt_bp.push_back('(');
            stk.emplace_back(c, louds.first_child(c));
        } else {
            stk.pop_back();
            rebuilt_bp.push_back(')');
        }
    }
    RC_ASSERT(rebuilt_bp == bp);
}

} // namespace

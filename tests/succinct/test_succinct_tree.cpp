#include "algoat/succinct/succinct_tree.hpp"
#include "succinct_tree_test_utils.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using algoat::succinct::BPTree;
using algoat::succinct::LOUDSTree;
using algoat::succinct::test_utils::generate_barabasi_albert_bp;
using algoat::succinct::test_utils::generate_uniform_random_bp;
using algoat::succinct::test_utils::PointerTreeOracle;

TEST(LOUDSTreeTest, DefaultAndEmptyConstruction) {
    LOUDSTree empty_default;
    EXPECT_EQ(empty_default.node_count(), 0U);
    EXPECT_GE(empty_default.size_in_bytes(), sizeof(LOUDSTree));
    EXPECT_EQ(empty_default.first_child(0), LOUDSTree::npos);
    EXPECT_EQ(empty_default.next_sibling(0), LOUDSTree::npos);
    EXPECT_EQ(empty_default.parent(0), LOUDSTree::npos);
    EXPECT_EQ(empty_default.degree(0), 0U);

    std::vector<std::size_t> empty_degrees;
    LOUDSTree empty_from_span{std::span<const std::size_t>{empty_degrees}};
    EXPECT_EQ(empty_from_span.node_count(), 0U);
    EXPECT_EQ(empty_from_span.first_child(0), LOUDSTree::npos);
}

TEST(LOUDSTreeTest, SingleNodeTree) {
    const std::vector<std::size_t> degrees = {0};
    LOUDSTree tree{std::span<const std::size_t>{degrees}};

    EXPECT_EQ(tree.node_count(), 1U);
    EXPECT_EQ(tree.degree(0), 0U);
    EXPECT_EQ(tree.first_child(0), LOUDSTree::npos);
    EXPECT_EQ(tree.next_sibling(0), LOUDSTree::npos);
    EXPECT_EQ(tree.parent(0), LOUDSTree::npos);

    EXPECT_EQ(tree.degree(1), 0U);
    EXPECT_EQ(tree.first_child(1), LOUDSTree::npos);
    EXPECT_EQ(tree.next_sibling(1), LOUDSTree::npos);
    EXPECT_EQ(tree.parent(1), LOUDSTree::npos);
    EXPECT_EQ(tree.parent(LOUDSTree::npos), LOUDSTree::npos);
}

TEST(LOUDSTreeTest, RejectsInvalidDegreeSequences) {
    const std::vector<std::size_t> single_nonzero = {1};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{single_nonzero}},
                 std::invalid_argument);

    const std::vector<std::size_t> all_zero_forest = {0, 0};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{all_zero_forest}},
                 std::invalid_argument);

    const std::vector<std::size_t> disconnected_prefix = {0, 1};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{disconnected_prefix}},
                 std::invalid_argument);

    const std::vector<std::size_t> excess_sum = {2, 0};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{excess_sum}}, std::invalid_argument);

    const std::vector<std::size_t> two_components = {1, 0, 1, 0};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{two_components}},
                 std::invalid_argument);

    const std::vector<std::size_t> overflow_sum = {std::numeric_limits<std::size_t>::max(), 2};
    EXPECT_THROW((void)LOUDSTree{std::span<const std::size_t>{overflow_sum}},
                 std::invalid_argument);
}

TEST(LOUDSTreeTest, WorkedSevenNodeTreeNavigation) {
    //         0 (d=3)
    //       / | \
    //      1  2  3
    //     /|     |
    //    4 5     6
    const std::vector<std::size_t> degrees = {3, 2, 0, 1, 0, 0, 0};
    LOUDSTree tree{std::span<const std::size_t>{degrees}};

    ASSERT_EQ(tree.node_count(), 7U);

    const std::array<std::size_t, 7> expected_parent = {LOUDSTree::npos, 0, 0, 0, 1, 1, 3};
    const std::array<std::size_t, 7> expected_first_child = {
        1, 4, LOUDSTree::npos, 6, LOUDSTree::npos, LOUDSTree::npos, LOUDSTree::npos};
    const std::array<std::size_t, 7> expected_next_sibling = {
        LOUDSTree::npos, 2, 3, LOUDSTree::npos, 5, LOUDSTree::npos, LOUDSTree::npos};

    for (std::size_t v = 0; v < degrees.size(); ++v) {
        EXPECT_EQ(tree.degree(v), degrees[v]) << "v=" << v;
        EXPECT_EQ(tree.parent(v), expected_parent[v]) << "v=" << v;
        EXPECT_EQ(tree.first_child(v), expected_first_child[v]) << "v=" << v;
        EXPECT_EQ(tree.next_sibling(v), expected_next_sibling[v]) << "v=" << v;
    }
}

TEST(LOUDSTreeTest, ChainStarAndCompleteKaryTopologies) {
    // Chain of 2000 nodes: degrees = [1, 1, ..., 1, 0]
    {
        constexpr std::size_t n = 2000;
        std::vector<std::size_t> degrees(n, 1);
        degrees.back() = 0;
        LOUDSTree tree{std::span<const std::size_t>{degrees}};
        ASSERT_EQ(tree.node_count(), n);
        for (std::size_t v = 0; v < n; ++v) {
            EXPECT_EQ(tree.degree(v), (v + 1U < n) ? 1U : 0U);
            EXPECT_EQ(tree.first_child(v), (v + 1U < n) ? (v + 1U) : LOUDSTree::npos);
            EXPECT_EQ(tree.parent(v), (v == 0) ? LOUDSTree::npos : (v - 1U));
            EXPECT_EQ(tree.next_sibling(v), LOUDSTree::npos);
        }
    }

    // Star of 2000 nodes: degrees = [1999, 0, ..., 0]
    {
        constexpr std::size_t n = 2000;
        std::vector<std::size_t> degrees(n, 0);
        degrees[0] = n - 1U;
        LOUDSTree tree{std::span<const std::size_t>{degrees}};
        ASSERT_EQ(tree.node_count(), n);
        EXPECT_EQ(tree.degree(0), n - 1U);
        EXPECT_EQ(tree.first_child(0), 1U);
        EXPECT_EQ(tree.parent(0), LOUDSTree::npos);
        EXPECT_EQ(tree.next_sibling(0), LOUDSTree::npos);
        for (std::size_t v = 1; v < n; ++v) {
            EXPECT_EQ(tree.degree(v), 0U);
            EXPECT_EQ(tree.first_child(v), LOUDSTree::npos);
            EXPECT_EQ(tree.parent(v), 0U);
            EXPECT_EQ(tree.next_sibling(v), (v + 1U < n) ? (v + 1U) : LOUDSTree::npos);
        }
    }

    // Complete 3-ary tree of 1000 nodes
    {
        constexpr std::size_t n = 1000;
        constexpr std::size_t k = 3;
        std::vector<std::size_t> degrees(n, 0);
        for (std::size_t v = 1; v < n; ++v) {
            ++degrees[(v - 1U) / k];
        }
        LOUDSTree tree{std::span<const std::size_t>{degrees}};
        for (std::size_t v = 0; v < n; ++v) {
            EXPECT_EQ(tree.degree(v), degrees[v]);
            if (v > 0) {
                EXPECT_EQ(tree.parent(v), (v - 1U) / k);
            }
            if (degrees[v] > 0) {
                EXPECT_EQ(tree.first_child(v), (v * k) + 1U);
            } else {
                EXPECT_EQ(tree.first_child(v), LOUDSTree::npos);
            }
        }
    }
}

TEST(LOUDSTreeTest, MemoryFootprintUnder030BytesPerNodeAtOneMillion) {
    constexpr std::size_t n = 1'000'000;
    std::vector<std::size_t> degrees(n, 0);
    for (std::size_t v = 1; v < n; ++v) {
        ++degrees[(v - 1U) / 4U];
    }
    LOUDSTree tree{std::span<const std::size_t>{degrees}};
    ASSERT_EQ(tree.node_count(), n);
    const double bytes_per_node =
        static_cast<double>(tree.size_in_bytes()) / static_cast<double>(n);
    EXPECT_LT(bytes_per_node, 0.30) << "LOUDSTree bytes/node=" << bytes_per_node;
    EXPECT_EQ(tree.parent(n - 1U), (n - 2U) / 4U);
}

TEST(BPTreeTest, DefaultAndEmptyConstruction) {
    BPTree empty_default;
    EXPECT_EQ(empty_default.node_count(), 0U);
    EXPECT_GE(empty_default.size_in_bytes(), sizeof(BPTree));
    EXPECT_EQ(empty_default.find_close(0), BPTree::npos);
    EXPECT_EQ(empty_default.find_open(0), BPTree::npos);
    EXPECT_EQ(empty_default.parent(0), BPTree::npos);
    EXPECT_EQ(empty_default.first_child(0), BPTree::npos);
    EXPECT_EQ(empty_default.next_sibling(0), BPTree::npos);
    EXPECT_EQ(empty_default.subtree_size(0), 0U);
    EXPECT_EQ(empty_default.depth(0), 0U);
    EXPECT_EQ(empty_default.lca(0, 0), BPTree::npos);

    BPTree empty_str{""};
    EXPECT_EQ(empty_str.node_count(), 0U);
}

TEST(BPTreeTest, SingleNodeAndInvalidInputs) {
    BPTree single{"()"};
    EXPECT_EQ(single.node_count(), 1U);
    EXPECT_EQ(single.find_close(0), 1U);
    EXPECT_EQ(single.find_close(1), BPTree::npos);
    EXPECT_EQ(single.find_close(2), BPTree::npos);
    EXPECT_EQ(single.find_open(1), 0U);
    EXPECT_EQ(single.find_open(0), BPTree::npos);
    EXPECT_EQ(single.find_open(2), BPTree::npos);
    EXPECT_EQ(single.depth(0), 0U);
    EXPECT_EQ(single.first_child(0), BPTree::npos);

    EXPECT_THROW((void)BPTree{"("}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{")"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{")("}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"(()"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"()()"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"(())()"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"(a)"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"((()"}, std::invalid_argument);
    EXPECT_THROW((void)BPTree{"(()))("}, std::invalid_argument);
}

TEST(BPTreeTest, WorkedSixNodeTreeFindCloseFindOpenDepthFirstChild) {
    //         0
    //        / \
    //       1   4
    //      / \   \
    //     2   3   5
    // idx:  0 1 2 3 4 5 6 7 8 9 10 11
    // bp :  ( ( ( ) ( ) ) ( ( )  )  )
    BPTree tree{"((()())(()))"};
    ASSERT_EQ(tree.node_count(), 6U);

    EXPECT_EQ(tree.find_close(0), 11U);
    EXPECT_EQ(tree.find_close(1), 6U);
    EXPECT_EQ(tree.find_close(2), 3U);
    EXPECT_EQ(tree.find_close(4), 5U);
    EXPECT_EQ(tree.find_close(7), 10U);
    EXPECT_EQ(tree.find_close(8), 9U);

    EXPECT_EQ(tree.find_open(11), 0U);
    EXPECT_EQ(tree.find_open(6), 1U);
    EXPECT_EQ(tree.find_open(3), 2U);
    EXPECT_EQ(tree.find_open(5), 4U);
    EXPECT_EQ(tree.find_open(10), 7U);
    EXPECT_EQ(tree.find_open(9), 8U);

    const std::array<std::size_t, 6> expected_depth = {0, 1, 2, 2, 1, 2};
    const std::array<std::size_t, 6> expected_first_child = {
        1, 2, BPTree::npos, BPTree::npos, 5, BPTree::npos};
    for (std::size_t v = 0; v < 6U; ++v) {
        EXPECT_EQ(tree.depth(v), expected_depth[v]) << "v=" << v;
        EXPECT_EQ(tree.first_child(v), expected_first_child[v]) << "v=" << v;
    }
}

TEST(BPTreeTest, MultiBlockFindCloseAndFindOpenAcrossSuperblocks) {
    // Chain of 10,000 nodes (20,000 bits -> crosses 1024-bit leaf blocks and 16384-bit superblocks)
    constexpr std::size_t n = 10'000;
    std::string chain(n, '(');
    chain.append(n, ')');
    BPTree tree{chain};
    ASSERT_EQ(tree.node_count(), n);
    for (std::size_t i = 0; i < n; i += 11U) {
        EXPECT_EQ(tree.find_close(i), (2U * n) - 1U - i) << "i=" << i;
        EXPECT_EQ(tree.find_open((2U * n) - 1U - i), i) << "i=" << i;
        EXPECT_EQ(tree.depth(i), i) << "i=" << i;
    }
    EXPECT_EQ(tree.find_close(0), (2U * n) - 1U);
    EXPECT_EQ(tree.find_open((2U * n) - 1U), 0U);
    EXPECT_EQ(tree.find_close(n - 1U), n);
    EXPECT_EQ(tree.find_open(n), n - 1U);
}

TEST(BPTreeTest, WorkedSixNodeTreeParentSubtreeSizeNextSiblingAndAllLcaPairs) {
    BPTree tree{"((()())(()))"};
    ASSERT_EQ(tree.node_count(), 6U);

    const std::array<std::size_t, 6> expected_parent = {BPTree::npos, 0, 1, 1, 0, 4};
    const std::array<std::size_t, 6> expected_subtree = {6, 3, 1, 1, 2, 1};
    const std::array<std::size_t, 6> expected_next_sibling = {
        BPTree::npos, 4, 3, BPTree::npos, BPTree::npos, BPTree::npos};

    for (std::size_t v = 0; v < 6U; ++v) {
        EXPECT_EQ(tree.parent(v), expected_parent[v]) << "v=" << v;
        EXPECT_EQ(tree.subtree_size(v), expected_subtree[v]) << "v=" << v;
        EXPECT_EQ(tree.next_sibling(v), expected_next_sibling[v]) << "v=" << v;
    }

    const std::array<std::array<std::size_t, 6>, 6> expected_lca = {{
        {0, 0, 0, 0, 0, 0},
        {0, 1, 1, 1, 0, 0},
        {0, 1, 2, 1, 0, 0},
        {0, 1, 1, 3, 0, 0},
        {0, 0, 0, 0, 4, 4},
        {0, 0, 0, 0, 4, 5},
    }};
    for (std::size_t u = 0; u < 6U; ++u) {
        for (std::size_t v = 0; v < 6U; ++v) {
            EXPECT_EQ(tree.lca(u, v), expected_lca[u][v]) << "u=" << u << " v=" << v;
        }
    }
    EXPECT_EQ(tree.lca(0, 6), BPTree::npos);
    EXPECT_EQ(tree.lca(6, 0), BPTree::npos);
}

TEST(BPTreeTest, LargeStarTreeParentSentinelAcrossSuperblocks) {
    // Star of 20,000 nodes: '(' + 19999*"()" + ')' -> 40,000 bits (> 2 superblocks of 16384 bits)
    // parent(19999) climbs entire rmM-tree and must hit sentinel -1 -> root 0.
    constexpr std::size_t n = 20'000;
    std::string star;
    star.reserve(2U * n);
    star.push_back('(');
    for (std::size_t i = 1; i < n; ++i) {
        star.append("()");
    }
    star.push_back(')');

    BPTree tree{star};
    ASSERT_EQ(tree.node_count(), n);
    EXPECT_EQ(tree.parent(0), BPTree::npos);
    EXPECT_EQ(tree.subtree_size(0), n);
    EXPECT_EQ(tree.first_child(0), 1U);
    EXPECT_EQ(tree.next_sibling(0), BPTree::npos);

    for (std::size_t v : {std::size_t{1}, std::size_t{511}, std::size_t{512}, std::size_t{513},
                          std::size_t{8192}, std::size_t{8193}, n - 2U, n - 1U}) {
        EXPECT_EQ(tree.parent(v), 0U) << "v=" << v;
        EXPECT_EQ(tree.subtree_size(v), 1U) << "v=" << v;
        EXPECT_EQ(tree.depth(v), 1U) << "v=" << v;
        EXPECT_EQ(tree.next_sibling(v), (v + 1U < n) ? (v + 1U) : BPTree::npos) << "v=" << v;
        EXPECT_EQ(tree.lca(1, v), (v == 1U) ? 1U : 0U) << "v=" << v;
        EXPECT_EQ(tree.lca(v, n - 1U), (v == n - 1U) ? v : 0U) << "v=" << v;
    }
}

TEST(BPTreeTest, DistantSuperblockRmqAndLcaRegimes) {
    // Root 0 with 5 large chains of 10,000 nodes each (50,001 nodes = 100,002 bits = 7 superblocks)
    constexpr std::size_t num_branches = 5;
    constexpr std::size_t branch_len = 10'000;
    std::string bp;
    bp.reserve(2U * (1U + (num_branches * branch_len)));
    bp.push_back('(');
    for (std::size_t b = 0; b < num_branches; ++b) {
        bp.append(branch_len, '(');
        bp.append(branch_len, ')');
    }
    bp.push_back(')');

    BPTree tree{bp};
    ASSERT_EQ(tree.node_count(), 1U + (num_branches * branch_len));

    for (std::size_t b1 = 0; b1 < num_branches; ++b1) {
        const std::size_t start1 = 1U + (b1 * branch_len);
        const std::size_t mid1 = start1 + 2345U;
        const std::size_t leaf1 = start1 + branch_len - 1U;
        EXPECT_EQ(tree.parent(start1), 0U);
        EXPECT_EQ(tree.subtree_size(start1), branch_len);
        EXPECT_EQ(tree.lca(start1, leaf1), start1);
        EXPECT_EQ(tree.lca(mid1, leaf1), mid1);
        EXPECT_EQ(tree.lca(leaf1, mid1), mid1);
        EXPECT_EQ(tree.next_sibling(start1),
                  (b1 + 1U < num_branches) ? (start1 + branch_len) : BPTree::npos);

        for (std::size_t b2 = b1 + 1U; b2 < num_branches; ++b2) {
            const std::size_t leaf2 = 1U + (b2 * branch_len) + branch_len - 1U;
            EXPECT_EQ(tree.lca(leaf1, leaf2), 0U) << "b1=" << b1 << " b2=" << b2;
            EXPECT_EQ(tree.lca(leaf2, mid1), 0U) << "b1=" << b1 << " b2=" << b2;
        }
    }
}

TEST(BPTreeTest, MemoryFootprintUnder030BytesPerNodeAtOneMillion) {
    constexpr std::size_t n = 1'000'000;
    // Build 1M-node broom tree: chain of 500k + star of 500k leaves
    std::string bp;
    bp.reserve(2U * n);
    bp.append(500'000, '(');
    for (std::size_t i = 0; i < 500'000; ++i) {
        bp.append("()");
    }
    bp.append(500'000, ')');

    BPTree tree{bp};
    ASSERT_EQ(tree.node_count(), n);
    const double bytes_per_node =
        static_cast<double>(tree.size_in_bytes()) / static_cast<double>(n);
    EXPECT_LT(bytes_per_node, 0.30) << "BPTree bytes/node=" << bytes_per_node;
    EXPECT_EQ(tree.parent(n - 1U), 499'999U);
    EXPECT_EQ(tree.lca(500'000U, n - 1U), 499'999U);
    EXPECT_EQ(tree.subtree_size(0), n);
}

TEST(SuccinctTreeDifferentialTest, LiteralPointerNodeTreeEquivalence) {
    struct RawPointerNode {
        std::size_t dfs_id{0};
        std::size_t bfs_id{0};
        std::size_t depth{0};
        std::size_t subtree_size{1};
        std::size_t degree{0};
        RawPointerNode* parent{nullptr};
        RawPointerNode* first_child{nullptr};
        RawPointerNode* last_child{nullptr};
        RawPointerNode* next_sibling{nullptr};
    };

    std::mt19937_64 rng(0xBADC0DE181ULL);
    std::vector<char> scratch;
    constexpr std::size_t n = 1024;
    const std::string bp = generate_uniform_random_bp(n, rng, scratch);

    std::vector<std::unique_ptr<RawPointerNode>> nodes;
    nodes.reserve(n);
    std::vector<RawPointerNode*> stk;
    stk.reserve(n);
    for (char ch : bp) {
        if (ch == '(') {
            auto node = std::make_unique<RawPointerNode>();
            RawPointerNode* ptr = node.get();
            ptr->dfs_id = nodes.size();
            ptr->depth = stk.size();
            if (!stk.empty()) {
                RawPointerNode* p = stk.back();
                ptr->parent = p;
                if (p->first_child == nullptr) {
                    p->first_child = ptr;
                } else {
                    p->last_child->next_sibling = ptr;
                }
                p->last_child = ptr;
                ++p->degree;
            }
            stk.push_back(ptr);
            nodes.push_back(std::move(node));
        } else {
            RawPointerNode* ptr = stk.back();
            stk.pop_back();
            if (!stk.empty()) {
                stk.back()->subtree_size += ptr->subtree_size;
            }
        }
    }

    std::vector<RawPointerNode*> bfs_nodes;
    bfs_nodes.reserve(n);
    std::vector<std::size_t> degrees;
    degrees.reserve(n);
    nodes[0]->bfs_id = 0;
    bfs_nodes.push_back(nodes[0].get());
    for (std::size_t head = 0; head < bfs_nodes.size(); ++head) {
        RawPointerNode* u = bfs_nodes[head];
        degrees.push_back(u->degree);
        for (RawPointerNode* c = u->first_child; c != nullptr; c = c->next_sibling) {
            c->bfs_id = bfs_nodes.size();
            bfs_nodes.push_back(c);
        }
    }

    LOUDSTree louds{std::span<const std::size_t>{degrees}};
    BPTree bp_tree{bp};

    for (std::size_t i = 0; i < n; ++i) {
        const RawPointerNode* u = nodes[i].get();
        EXPECT_EQ(louds.degree(u->bfs_id), u->degree);
        EXPECT_EQ(louds.parent(u->bfs_id), u->parent ? u->parent->bfs_id : LOUDSTree::npos);
        EXPECT_EQ(louds.first_child(u->bfs_id),
                  u->first_child ? u->first_child->bfs_id : LOUDSTree::npos);
        EXPECT_EQ(louds.next_sibling(u->bfs_id),
                  u->next_sibling ? u->next_sibling->bfs_id : LOUDSTree::npos);

        EXPECT_EQ(bp_tree.parent(u->dfs_id), u->parent ? u->parent->dfs_id : BPTree::npos);
        EXPECT_EQ(bp_tree.first_child(u->dfs_id),
                  u->first_child ? u->first_child->dfs_id : BPTree::npos);
        EXPECT_EQ(bp_tree.next_sibling(u->dfs_id),
                  u->next_sibling ? u->next_sibling->dfs_id : BPTree::npos);
        EXPECT_EQ(bp_tree.subtree_size(u->dfs_id), u->subtree_size);
        EXPECT_EQ(bp_tree.depth(u->dfs_id), u->depth);
    }

    // Naive pointer-walk LCA vs BPTree::lca
    auto ptr_lca = [](RawPointerNode* a, RawPointerNode* b) {
        while (a->depth > b->depth) {
            a = a->parent;
        }
        while (b->depth > a->depth) {
            b = b->parent;
        }
        while (a != b) {
            a = a->parent;
            b = b->parent;
        }
        return a->dfs_id;
    };
    for (std::size_t q = 0; q < 256U; ++q) {
        const std::size_t u = rng() % n;
        const std::size_t v = rng() % n;
        EXPECT_EQ(bp_tree.lca(u, v), ptr_lca(nodes[u].get(), nodes[v].get()));
    }
}

void verify_tree_equivalence(std::string_view bp, std::mt19937_64& rng, bool exhaustive) {
    const PointerTreeOracle oracle = PointerTreeOracle::from_bp(bp);
    const std::size_t n = oracle.n;

    LOUDSTree louds{std::span<const std::size_t>{oracle.bfs_degrees}};
    BPTree bp_tree{bp};

    ASSERT_EQ(louds.node_count(), n);
    ASSERT_EQ(bp_tree.node_count(), n);

    const std::size_t node_samples = exhaustive ? n : std::min<std::size_t>(n, 512U);
    for (std::size_t s = 0; s < node_samples; ++s) {
        const std::size_t u_dfs = exhaustive ? s : (rng() % n);
        const std::size_t u_bfs = oracle.dfs_to_bfs[u_dfs];

        ASSERT_EQ(louds.degree(u_bfs), oracle.degree[u_dfs]);

        const std::size_t louds_p = louds.parent(u_bfs);
        if (oracle.parent[u_dfs] == PointerTreeOracle::npos) {
            ASSERT_EQ(louds_p, LOUDSTree::npos);
        } else {
            ASSERT_EQ(louds_p, oracle.dfs_to_bfs[oracle.parent[u_dfs]]);
        }

        const std::size_t louds_fc = louds.first_child(u_bfs);
        if (oracle.first_child[u_dfs] == PointerTreeOracle::npos) {
            ASSERT_EQ(louds_fc, LOUDSTree::npos);
        } else {
            ASSERT_EQ(louds_fc, oracle.dfs_to_bfs[oracle.first_child[u_dfs]]);
        }

        const std::size_t louds_ns = louds.next_sibling(u_bfs);
        if (oracle.next_sibling[u_dfs] == PointerTreeOracle::npos) {
            ASSERT_EQ(louds_ns, LOUDSTree::npos);
        } else {
            ASSERT_EQ(louds_ns, oracle.dfs_to_bfs[oracle.next_sibling[u_dfs]]);
        }

        const std::size_t open_i = oracle.bp_open_pos[u_dfs];
        const std::size_t close_j = oracle.bp_close_pos[u_dfs];
        ASSERT_EQ(bp_tree.find_close(open_i), close_j);
        ASSERT_EQ(bp_tree.find_open(close_j), open_i);
        ASSERT_EQ(bp_tree.parent(u_dfs), oracle.parent[u_dfs]);
        ASSERT_EQ(bp_tree.first_child(u_dfs), oracle.first_child[u_dfs]);
        ASSERT_EQ(bp_tree.next_sibling(u_dfs), oracle.next_sibling[u_dfs]);
        ASSERT_EQ(bp_tree.subtree_size(u_dfs), oracle.subtree_size[u_dfs]);
        ASSERT_EQ(bp_tree.depth(u_dfs), oracle.depth[u_dfs]);
    }

    const std::size_t lca_pairs = exhaustive ? std::min<std::size_t>(n * n, 64U) : 512U;
    for (std::size_t k = 0; k < lca_pairs; ++k) {
        const std::size_t u = rng() % n;
        const std::size_t v = rng() % n;
        ASSERT_EQ(bp_tree.lca(u, v), oracle.lca(u, v)) << "n=" << n << " u=" << u << " v=" << v;
    }
}

TEST(SuccinctTreeDifferentialTest, AdversarialAndBoundaryTopologies) {
    std::mt19937_64 rng(0xC0FFEE181ULL);
    std::vector<char> scratch;

    for (std::size_t n :
         {std::size_t{1},    std::size_t{2},    std::size_t{3},    std::size_t{31},
          std::size_t{32},   std::size_t{33},   std::size_t{63},   std::size_t{64},
          std::size_t{65},   std::size_t{127},  std::size_t{128},  std::size_t{129},
          std::size_t{255},  std::size_t{256},  std::size_t{257},  std::size_t{511},
          std::size_t{512},  std::size_t{513},  std::size_t{1024}, std::size_t{4095},
          std::size_t{4096}, std::size_t{4097}, std::size_t{8192}}) {
        const std::string bp = generate_uniform_random_bp(n, rng, scratch);
        verify_tree_equivalence(bp, rng, n <= 513U);
    }

    // Left-leaning comb & right-leaning comb crossing multiple superblocks (N = 10,001)
    {
        constexpr std::size_t spine = 5000;
        std::string left_comb;
        left_comb.reserve((4U * spine) + 2U);
        left_comb.push_back('(');
        for (std::size_t i = 0; i < spine; ++i) {
            left_comb.append("()(");
        }
        left_comb.append(spine, ')');
        left_comb.push_back(')');
        verify_tree_equivalence(left_comb, rng, false);

        std::string right_comb;
        right_comb.reserve((4U * spine) + 2U);
        right_comb.push_back('(');
        right_comb.append(spine, '(');
        for (std::size_t i = 0; i < spine; ++i) {
            right_comb.append(")()");
        }
        right_comb.push_back(')');
        verify_tree_equivalence(right_comb, rng, false);
    }

    // Sawtooth (oscillating excess across blocks)
    {
        std::string sawtooth;
        sawtooth.push_back('(');
        for (std::size_t wave = 0; wave < 200U; ++wave) {
            sawtooth.append(64, '(');
            for (std::size_t l = 0; l < 16U; ++l) {
                sawtooth.append("()");
            }
            sawtooth.append(64, ')');
        }
        sawtooth.push_back(')');
        verify_tree_equivalence(sawtooth, rng, false);
    }

    // Barabasi-Albert preferential attachment hubs
    for (std::size_t n : {std::size_t{100}, std::size_t{2000}, std::size_t{20000}}) {
        const std::string bp = generate_barabasi_albert_bp(n, rng);
        verify_tree_equivalence(bp, rng, n <= 100U);
    }
}

TEST(SuccinctTreeDifferentialTest, OneHundredThousandRandomTreesEquivalenceUpToOneMillion) {
    std::mt19937_64 rng(0x1815ECC1ULL);
    std::vector<char> scratch;

    constexpr std::size_t kSmallCount = 99'990;
    for (std::size_t t = 0; t < kSmallCount; ++t) {
        const std::size_t n = 1U + (rng() % 40U);
        const std::string bp = generate_uniform_random_bp(n, rng, scratch);
        verify_tree_equivalence(bp, rng, true);
    }

    constexpr std::array<std::size_t, 10> kLargeSizes = {
        100, 500, 1'000, 5'000, 10'000, 25'000, 50'000, 100'000, 250'000, 1'000'000};
    for (std::size_t idx = 0; idx < kLargeSizes.size(); ++idx) {
        const std::size_t n = kLargeSizes[idx];
        const std::string bp = (idx % 2U == 0U) ? generate_uniform_random_bp(n, rng, scratch)
                                                : generate_barabasi_albert_bp(n, rng);
        verify_tree_equivalence(bp, rng, false);

        if (n >= 100'000U) {
            const PointerTreeOracle oracle = PointerTreeOracle::from_bp(bp);
            LOUDSTree louds{std::span<const std::size_t>{oracle.bfs_degrees}};
            BPTree bp_tree{bp};
            EXPECT_LT(static_cast<double>(louds.size_in_bytes()) / static_cast<double>(n), 0.30);
            EXPECT_LT(static_cast<double>(bp_tree.size_in_bytes()) / static_cast<double>(n), 0.30);
        }
    }
}

} // namespace

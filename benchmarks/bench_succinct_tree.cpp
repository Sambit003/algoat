#include "algoat/succinct/succinct_tree.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using algoat::succinct::BPTree;
using algoat::succinct::LOUDSTree;

constexpr std::size_t kQueryMask = 65535U;
constexpr std::size_t kQueryCount = kQueryMask + 1U;

struct BenchTreeData {
    std::string bp;
    std::vector<std::size_t> bfs_degrees;
};

BenchTreeData build_random_tree(std::size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> first_child(n, kNone);
    std::vector<std::size_t> last_child(n, kNone);
    std::vector<std::size_t> next_sibling(n, kNone);
    std::vector<std::size_t> degree(n, 0U);

    for (std::size_t v = 1; v < n; ++v) {
        const std::size_t p = static_cast<std::size_t>(rng() % v);
        if (first_child[p] == kNone) {
            first_child[p] = v;
        } else {
            next_sibling[last_child[p]] = v;
        }
        last_child[p] = v;
        ++degree[p];
    }

    BenchTreeData out;
    out.bp.reserve(2U * n);
    std::vector<std::pair<std::size_t, std::size_t>> stk;
    stk.reserve(n);
    stk.emplace_back(0U, first_child[0]);
    out.bp.push_back('(');
    while (!stk.empty()) {
        if (stk.back().second != kNone) {
            const std::size_t c = stk.back().second;
            stk.back().second = next_sibling[c];
            out.bp.push_back('(');
            stk.emplace_back(c, first_child[c]);
        } else {
            stk.pop_back();
            out.bp.push_back(')');
        }
    }

    std::vector<std::size_t> queue;
    queue.reserve(n);
    out.bfs_degrees.reserve(n);
    queue.push_back(0U);
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::size_t u = queue[head];
        out.bfs_degrees.push_back(degree[u]);
        for (std::size_t c = first_child[u]; c != kNone; c = next_sibling[c]) {
            queue.push_back(c);
        }
    }
    return out;
}

std::vector<std::size_t> make_queries(std::size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> q(kQueryCount);
    for (std::size_t& x : q) {
        x = static_cast<std::size_t>(rng() % n);
    }
    return q;
}

template <typename Tree, typename QueryFn>
void run_unary_query_benchmark(benchmark::State& state, const Tree& tree, uint64_t query_seed,
                               QueryFn&& fn) {
    const std::size_t n = tree.node_count();
    const auto queries = make_queries(n, query_seed);
    std::size_t idx = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(fn(tree, queries[idx]));
        idx = (idx + 1U) & kQueryMask;
    }
    state.SetItemsProcessed(state.iterations());
    state.counters["bytes_per_node"] =
        static_cast<double>(tree.size_in_bytes()) / static_cast<double>(n);
}

void BM_LOUDSTree_Parent(benchmark::State& state) {
    const auto data = build_random_tree(static_cast<std::size_t>(state.range(0)), 42ULL);
    const LOUDSTree tree{std::span<const std::size_t>{data.bfs_degrees}};
    run_unary_query_benchmark(state, tree, 101ULL,
                              [](const LOUDSTree& t, std::size_t v) { return t.parent(v); });
}
BENCHMARK(BM_LOUDSTree_Parent)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

void BM_LOUDSTree_FirstChild(benchmark::State& state) {
    const auto data = build_random_tree(static_cast<std::size_t>(state.range(0)), 42ULL);
    const LOUDSTree tree{std::span<const std::size_t>{data.bfs_degrees}};
    run_unary_query_benchmark(state, tree, 202ULL,
                              [](const LOUDSTree& t, std::size_t v) { return t.first_child(v); });
}
BENCHMARK(BM_LOUDSTree_FirstChild)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

void BM_BPTree_SubtreeSize(benchmark::State& state) {
    const auto data = build_random_tree(static_cast<std::size_t>(state.range(0)), 42ULL);
    const BPTree tree{data.bp};
    run_unary_query_benchmark(state, tree, 303ULL,
                              [](const BPTree& t, std::size_t v) { return t.subtree_size(v); });
}
BENCHMARK(BM_BPTree_SubtreeSize)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

void BM_BPTree_Parent(benchmark::State& state) {
    const auto data = build_random_tree(static_cast<std::size_t>(state.range(0)), 42ULL);
    const BPTree tree{data.bp};
    run_unary_query_benchmark(state, tree, 404ULL,
                              [](const BPTree& t, std::size_t v) { return t.parent(v); });
}
BENCHMARK(BM_BPTree_Parent)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

void BM_BPTree_Depth(benchmark::State& state) {
    const auto data = build_random_tree(static_cast<std::size_t>(state.range(0)), 42ULL);
    const BPTree tree{data.bp};
    run_unary_query_benchmark(state, tree, 455ULL,
                              [](const BPTree& t, std::size_t v) { return t.depth(v); });
}
BENCHMARK(BM_BPTree_Depth)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

void BM_BPTree_LCA(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto data = build_random_tree(n, 42ULL);
    const BPTree tree{data.bp};
    const auto queries_u = make_queries(n, 505ULL);
    const auto queries_v = make_queries(n, 606ULL);

    std::size_t idx = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(tree.lca(queries_u[idx], queries_v[idx]));
        idx = (idx + 1U) & kQueryMask;
    }
    state.SetItemsProcessed(state.iterations());
    state.counters["bytes_per_node"] =
        static_cast<double>(tree.size_in_bytes()) / static_cast<double>(n);
}
BENCHMARK(BM_BPTree_LCA)->Arg(10'000)->Arg(100'000)->Arg(1'000'000);

} // namespace

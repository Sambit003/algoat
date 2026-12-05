#include "algoat/sketches/count_min.hpp"
#include "algoat/sketches/detail/hash.hpp"
#include "algoat/sketches/heavy_keeper.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace algoat::sketches;

namespace {

std::vector<uint64_t> make_zipf_stream(std::size_t n_items, std::size_t universe, double alpha,
                                       uint64_t seed) {
    std::vector<double> prob(universe);
    std::vector<std::size_t> alias(universe);
    std::vector<double> weights(universe);
    double sum = 0.0;
    for (std::size_t i = 0; i < universe; ++i) {
        weights[i] = std::pow(static_cast<double>(i + 1), -alpha);
        sum += weights[i];
    }

    std::vector<std::size_t> small;
    std::vector<std::size_t> large;
    small.reserve(universe);
    large.reserve(universe);
    const double scale = static_cast<double>(universe) / sum;
    for (std::size_t i = 0; i < universe; ++i) {
        prob[i] = weights[i] * scale;
        if (prob[i] < 1.0) {
            small.push_back(i);
        } else {
            large.push_back(i);
        }
    }
    while (!small.empty() && !large.empty()) {
        const std::size_t l = small.back();
        small.pop_back();
        const std::size_t g = large.back();
        large.pop_back();
        alias[l] = g;
        prob[g] = (prob[g] + prob[l]) - 1.0;
        if (prob[g] < 1.0) {
            small.push_back(g);
        } else {
            large.push_back(g);
        }
    }
    while (!large.empty()) {
        prob[large.back()] = 1.0;
        large.pop_back();
    }
    while (!small.empty()) {
        prob[small.back()] = 1.0;
        small.pop_back();
    }

    std::vector<uint64_t> stream(n_items);
    uint64_t rng = seed;
    constexpr double kInvTwoPow53 = 1.1102230246251565404236316680908e-16;
    for (std::size_t i = 0; i < n_items; ++i) {
        rng = detail::splitmix64(rng);
        const std::size_t col =
            static_cast<std::size_t>(detail::hk_mulhi_u64(rng, static_cast<uint64_t>(universe)));
        rng = detail::splitmix64(rng);
        const double u = static_cast<double>(rng >> 11) * kInvTwoPow53;
        stream[i] = static_cast<uint64_t>((u < prob[col] ? col : alias[col]) + 1);
    }
    return stream;
}

const std::vector<uint64_t>& zipf_stream_1_1() {
    static const auto s = make_zipf_stream(1 << 20, 100000, 1.1, 0x123456789ABCDEF0ULL);
    return s;
}

const std::vector<uint64_t>& zipf_stream_1_5() {
    static const auto s = make_zipf_stream(1 << 20, 100000, 1.5, 0xFEDCBA9876543210ULL);
    return s;
}

const std::vector<uint64_t>& zipf_stream_2_0() {
    static const auto s = make_zipf_stream(1 << 20, 100000, 2.0, 0x0F1E2D3C4B5A6978ULL);
    return s;
}

const std::vector<std::string>& zipf_flow_strings_1_2() {
    static const auto s = [] {
        const auto ids = make_zipf_stream(1 << 18, 50000, 1.2, 0xCAFEBABE12345678ULL);
        std::vector<std::string> flows;
        flows.reserve(ids.size());
        for (uint64_t id : ids) {
            flows.push_back("10.0." + std::to_string((id >> 8) & 0xFFU) + "." +
                            std::to_string(id & 0xFFU) + ":" + std::to_string(1024 + (id % 60000)));
        }
        return flows;
    }();
    return s;
}

} // namespace

static void BM_HeavyKeeper_Update_Zipf11(benchmark::State& state) {
    const auto& stream = zipf_stream_1_1();
    const std::size_t mask = stream.size() - 1;
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    std::size_t idx = 0;

    for (auto _ : state) {
        hk.update(stream[idx++ & mask], 1);
    }
    benchmark::DoNotOptimize(hk.estimate(1ULL));
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Update_Zipf11);

static void BM_SpaceSaving_Add_Zipf11(benchmark::State& state) {
    const auto& stream = zipf_stream_1_1();
    const std::size_t mask = stream.size() - 1;
    SpaceSavingHeavyHitters<uint64_t, 100> ss;
    std::size_t idx = 0;

    for (auto _ : state) {
        ss.add(stream[idx++ & mask], 1);
    }
    auto top = ss.top_k();
    benchmark::DoNotOptimize(top);
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpaceSaving_Add_Zipf11);

static void BM_HeavyKeeper_Update_Zipf15(benchmark::State& state) {
    const auto& stream = zipf_stream_1_5();
    const std::size_t mask = stream.size() - 1;
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    std::size_t idx = 0;

    for (auto _ : state) {
        hk.update(stream[idx++ & mask], 1);
    }
    benchmark::DoNotOptimize(hk.estimate(1ULL));
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Update_Zipf15);

static void BM_SpaceSaving_Add_Zipf15(benchmark::State& state) {
    const auto& stream = zipf_stream_1_5();
    const std::size_t mask = stream.size() - 1;
    SpaceSavingHeavyHitters<uint64_t, 100> ss;
    std::size_t idx = 0;

    for (auto _ : state) {
        ss.add(stream[idx++ & mask], 1);
    }
    auto top = ss.top_k();
    benchmark::DoNotOptimize(top);
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpaceSaving_Add_Zipf15);

static void BM_HeavyKeeper_Update_Zipf20(benchmark::State& state) {
    const auto& stream = zipf_stream_2_0();
    const std::size_t mask = stream.size() - 1;
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    std::size_t idx = 0;

    for (auto _ : state) {
        hk.update(stream[idx++ & mask], 1);
    }
    benchmark::DoNotOptimize(hk.estimate(1ULL));
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Update_Zipf20);

static void BM_SpaceSaving_Add_Zipf20(benchmark::State& state) {
    const auto& stream = zipf_stream_2_0();
    const std::size_t mask = stream.size() - 1;
    SpaceSavingHeavyHitters<uint64_t, 100> ss;
    std::size_t idx = 0;

    for (auto _ : state) {
        ss.add(stream[idx++ & mask], 1);
    }
    auto top = ss.top_k();
    benchmark::DoNotOptimize(top);
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpaceSaving_Add_Zipf20);

static void BM_HeavyKeeper_Update_StringFlow(benchmark::State& state) {
    const auto& stream = zipf_flow_strings_1_2();
    const std::size_t mask = stream.size() - 1;
    HeavyKeeper<std::string, 100, 4, 2048> hk;
    std::size_t idx = 0;

    for (auto _ : state) {
        hk.update(stream[idx++ & mask], 1);
    }
    benchmark::DoNotOptimize(hk.top_k().size());
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Update_StringFlow);

static void BM_SpaceSaving_Add_StringFlow(benchmark::State& state) {
    const auto& stream = zipf_flow_strings_1_2();
    const std::size_t mask = stream.size() - 1;
    SpaceSavingHeavyHitters<std::string, 100> ss;
    std::size_t idx = 0;

    for (auto _ : state) {
        ss.add(stream[idx++ & mask], 1);
    }
    auto top = ss.top_k();
    benchmark::DoNotOptimize(top);
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpaceSaving_Add_StringFlow);

static void BM_HeavyKeeper_Update_HighChurn(benchmark::State& state) {
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    uint64_t key = 0x9e3779b97f4a7c15ULL;

    for (auto _ : state) {
        key = detail::splitmix64(key);
        hk.update(key & 0xFFFFULL, 1);
    }
    benchmark::DoNotOptimize(hk.estimate(1ULL));
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Update_HighChurn);

static void BM_SpaceSaving_Add_HighChurn(benchmark::State& state) {
    SpaceSavingHeavyHitters<uint64_t, 100> ss;
    uint64_t key = 0x9e3779b97f4a7c15ULL;

    for (auto _ : state) {
        key = detail::splitmix64(key);
        ss.add(key & 0xFFFFULL, 1);
    }
    auto top = ss.top_k();
    benchmark::DoNotOptimize(top);
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpaceSaving_Add_HighChurn);

static void BM_HeavyKeeper_Estimate(benchmark::State& state) {
    const auto& stream = zipf_stream_1_1();
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    for (uint64_t key : stream) {
        hk.update(key, 1);
    }
    const std::size_t mask = stream.size() - 1;
    std::size_t idx = 0;

    for (auto _ : state) {
        auto est = hk.estimate(stream[idx++ & mask]);
        benchmark::DoNotOptimize(est);
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_HeavyKeeper_Estimate);

static void BM_HeavyKeeper_TopK(benchmark::State& state) {
    const auto& stream = zipf_stream_1_1();
    HeavyKeeper<uint64_t, 100, 4, 2048> hk;
    for (uint64_t key : stream) {
        hk.update(key, 1);
    }

    for (auto _ : state) {
        auto top = hk.top_k();
        benchmark::DoNotOptimize(top);
    }
}
BENCHMARK(BM_HeavyKeeper_TopK);

static void BM_HeavyKeeper_vs_CMS_FPR(benchmark::State& state) {
    constexpr std::size_t kTopK = 100;
    constexpr std::size_t kUniverse = 200000;
    const auto stream = make_zipf_stream(1000000, kUniverse, 1.0, 0xDEADBEEFULL);

    double hk_fpr = 0.0;
    double cms_fpr = 0.0;
    for (auto _ : state) {
        HeavyKeeper<uint64_t, kTopK, 4, 512> hk(1.08, 0xDEADBEEFULL);
        CountMinSketch<uint64_t, uint32_t> cms(0.0053, 0.02, false);
        std::unordered_map<uint64_t, uint32_t> cms_heap;
        cms_heap.reserve(kTopK * 2);
        uint64_t cms_min_key = 0;
        uint32_t cms_min_val = 0;
        auto recompute_min = [&]() {
            cms_min_val = std::numeric_limits<uint32_t>::max();
            for (const auto& [k, v] : cms_heap) {
                if (v < cms_min_val) {
                    cms_min_val = v;
                    cms_min_key = k;
                }
            }
        };

        std::vector<uint64_t> exact(kUniverse + 1, 0);
        for (uint64_t key : stream) {
            hk.update(key, 1);
            cms.add(key, 1);
            ++exact[key];

            const uint32_t est = cms.estimate(key);
            auto it = cms_heap.find(key);
            if (it != cms_heap.end()) {
                it->second = est;
                if (key == cms_min_key) {
                    recompute_min();
                }
            } else if (cms_heap.size() < kTopK) {
                cms_heap.emplace(key, est);
                if (cms_heap.size() == kTopK) {
                    recompute_min();
                }
            } else if (est > cms_min_val) {
                cms_heap.erase(cms_min_key);
                cms_heap.emplace(key, est);
                recompute_min();
            }
        }

        std::vector<uint64_t> sorted(exact.begin() + 1, exact.end());
        std::nth_element(sorted.begin(), sorted.begin() + (kTopK - 1), sorted.end(),
                         std::greater<uint64_t>{});
        const uint64_t kth = sorted[kTopK - 1];

        std::size_t hk_fp = 0;
        for (const auto& hh : hk.top_k()) {
            if (exact[hh.key] < kth) {
                ++hk_fp;
            }
        }
        std::size_t cms_fp = 0;
        for (const auto& [k, _] : cms_heap) {
            if (exact[k] < kth) {
                ++cms_fp;
            }
        }

        hk_fpr = static_cast<double>(hk_fp) / static_cast<double>(kTopK);
        cms_fpr = static_cast<double>(cms_fp) / static_cast<double>(kTopK);
        benchmark::DoNotOptimize(hk_fpr);
        benchmark::DoNotOptimize(cms_fpr);
    }

    state.counters["hk_fpr"] = hk_fpr;
    state.counters["cms_fpr"] = cms_fpr;
}
BENCHMARK(BM_HeavyKeeper_vs_CMS_FPR)->Iterations(1);

#include <algoat/hash/hash.hpp>
#include <algoat/hash/mphf.hpp>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using algoat::hash::MPHFConfig;
using algoat::hash::PTHash;
using algoat::hash::RecSplit;
using algoat::hash::XxHash3Hasher;

namespace {

constexpr std::size_t kQueryBatchSize = 65536U;

// Open-addressing linear-probing flat hash map baseline (70% max load factor)
template <typename Key, typename Value> class OpenAddressingFlatMap {
public:
    struct Slot {
        Key key{};
        Value value{};
        std::uint8_t occupied{0U};
    };

    explicit OpenAddressingFlatMap(std::size_t expected_size) {
        std::size_t cap = 16U;
        while (cap * 7U < expected_size * 10U) {
            cap <<= 1U;
        }
        slots_.resize(cap);
        mask_ = cap - 1U;
    }

    void insert(const Key& key, Value value) {
        std::size_t idx = hasher_(key) & mask_;
        while (slots_[idx].occupied != 0U) {
            if (slots_[idx].key == key) {
                slots_[idx].value = value;
                return;
            }
            idx = (idx + 1U) & mask_;
        }
        slots_[idx].key = key;
        slots_[idx].value = value;
        slots_[idx].occupied = 1U;
    }

    [[nodiscard]] Value find_unchecked(const Key& key) const noexcept {
        std::size_t idx = hasher_(key) & mask_;
        while (slots_[idx].occupied != 0U) {
            if (slots_[idx].key == key) {
                return slots_[idx].value;
            }
            idx = (idx + 1U) & mask_;
        }
        return Value{};
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return sizeof(*this) + slots_.size() * sizeof(Slot);
    }

private:
    std::vector<Slot> slots_;
    std::size_t mask_{0U};
    XxHash3Hasher<Key> hasher_{};
};

std::vector<std::uint64_t> make_uint64_keys(std::size_t n) {
    std::mt19937_64 rng(20261207ULL);
    std::vector<std::uint64_t> keys(n);
    for (std::size_t i = 0U; i < n; ++i) {
        keys[i] = rng();
    }
    return keys;
}

struct StringCorpus {
    std::string arena;
    std::vector<std::string_view> views;
};

StringCorpus make_string_keys(std::size_t n) {
    StringCorpus corpus;
    corpus.arena.resize(n * 16U);
    corpus.views.resize(n);
    std::mt19937_64 rng(20261208ULL);
    constexpr std::string_view kHex = "0123456789abcdef";
    for (std::size_t i = 0U; i < n; ++i) {
        const std::uint64_t v = rng();
        char* dst = corpus.arena.data() + (i * 16U);
        for (std::size_t b = 0U; b < 16U; ++b) {
            dst[b] = kHex[(v >> (b * 4U)) & 0xFU];
        }
        corpus.views[i] = std::string_view(dst, 16U);
    }
    return corpus;
}

template <typename Key>
std::vector<Key> make_queries(const std::vector<Key>& keys, std::uint64_t seed) {
    std::vector<Key> queries(kQueryBatchSize);
    std::mt19937_64 qrng(seed);
    const std::size_t n = keys.size();
    for (std::size_t i = 0U; i < kQueryBatchSize; ++i) {
        queries[i] = keys[qrng() % n];
    }
    return queries;
}

// ─── Pure MPHF Query Latency (uint64_t) ───────────────────────────────────────

static void BM_PTHash_Query_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const double target_bpk = static_cast<double>(state.range(1)) / 10.0;
    const auto keys = make_uint64_keys(n);
    const PTHash<std::uint64_t> mphf(keys.begin(), keys.end(), MPHFConfig{target_bpk, 13374242ULL});
    const auto queries = make_queries(keys, 999ULL);

    std::size_t qi = 0U;
    std::size_t acc = 0U;
    for (auto _ : state) {
        acc += mphf(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["bits_per_key"] = mphf.bits_per_key();
    state.counters["bytes"] = static_cast<double>(mphf.size_in_bytes());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_PTHash_Query_Uint64)
    ->Args({10000, 30})
    ->Args({1000000, 30})
    ->Args({1000000, 22})
    ->Args({1000000, 34})
    ->Args({10000000, 30});

static void BM_PTHash_DependentLatency_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    const PTHash<std::uint64_t> mphf(keys.begin(), keys.end(), MPHFConfig{3.0, 13374242ULL});
    const auto queries = make_queries(keys, 999ULL);

    std::size_t acc = 0U;
    std::size_t step = 0U;
    for (auto _ : state) {
        const std::size_t idx = (step + acc) & (kQueryBatchSize - 1U);
        acc ^= mphf(queries[idx]);
        ++step;
    }
    benchmark::DoNotOptimize(acc);

    state.counters["bits_per_key"] = mphf.bits_per_key();
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_PTHash_DependentLatency_Uint64)->Arg(10000)->Arg(1000000)->Arg(10000000);

static void BM_RecSplit_Query_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    const RecSplit<std::uint64_t> mphf(keys.begin(), keys.end(), 8U, 100U);
    const auto queries = make_queries(keys, 999ULL);

    std::size_t qi = 0U;
    std::size_t acc = 0U;
    for (auto _ : state) {
        acc += mphf(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["bits_per_key"] = mphf.bits_per_key();
    state.counters["bytes"] = static_cast<double>(mphf.size_in_bytes());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_RecSplit_Query_Uint64)->Arg(10000)->Arg(1000000);

// ─── Static Dictionary Lookup: PTHash & RecSplit vs FlatHashMap vs unordered_map

static void BM_PTHash_StaticDict_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    const PTHash<std::uint64_t> mphf(keys.begin(), keys.end(), MPHFConfig{3.0, 13374242ULL});
    std::vector<std::uint64_t> values(n);
    for (std::size_t i = 0U; i < n; ++i) {
        values[mphf(keys[i])] = i;
    }
    const auto queries = make_queries(keys, 777ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        acc += values[mphf(queries[qi])];
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    const std::size_t total_bytes = mphf.size_in_bytes() + values.size() * sizeof(std::uint64_t);
    state.counters["mphf_bpk"] = mphf.bits_per_key();
    state.counters["total_bytes"] = static_cast<double>(total_bytes);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_PTHash_StaticDict_Uint64)->Arg(10000)->Arg(1000000);

static void BM_RecSplit_StaticDict_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    const RecSplit<std::uint64_t> mphf(keys.begin(), keys.end(), 8U, 100U);
    std::vector<std::uint64_t> values(n);
    for (std::size_t i = 0U; i < n; ++i) {
        values[mphf(keys[i])] = i;
    }
    const auto queries = make_queries(keys, 777ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        acc += values[mphf(queries[qi])];
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    const std::size_t total_bytes = mphf.size_in_bytes() + values.size() * sizeof(std::uint64_t);
    state.counters["mphf_bpk"] = mphf.bits_per_key();
    state.counters["total_bytes"] = static_cast<double>(total_bytes);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_RecSplit_StaticDict_Uint64)->Arg(10000)->Arg(1000000);

static void BM_FlatHashMap_Lookup_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    OpenAddressingFlatMap<std::uint64_t, std::uint64_t> flat(n);
    for (std::size_t i = 0U; i < n; ++i) {
        flat.insert(keys[i], i);
    }
    const auto queries = make_queries(keys, 777ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        acc += flat.find_unchecked(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["total_bytes"] = static_cast<double>(flat.size_in_bytes());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_FlatHashMap_Lookup_Uint64)->Arg(10000)->Arg(1000000);

static void BM_UnorderedMap_Lookup_Uint64(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto keys = make_uint64_keys(n);
    std::unordered_map<std::uint64_t, std::uint64_t, XxHash3Hasher<std::uint64_t>> umap;
    umap.reserve(n);
    for (std::size_t i = 0U; i < n; ++i) {
        umap.emplace(keys[i], i);
    }
    const auto queries = make_queries(keys, 777ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        auto it = umap.find(queries[qi]);
        acc += (it != umap.end()) ? it->second : 0ULL;
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    const std::size_t est_bytes =
        umap.bucket_count() * sizeof(void*) + n * (sizeof(std::uint64_t) * 2U + sizeof(void*) * 2U);
    state.counters["est_bytes"] = static_cast<double>(est_bytes);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_UnorderedMap_Lookup_Uint64)->Arg(10000)->Arg(1000000);

// ─── String Key Query & Lookup Benchmarks ─────────────────────────────────────

static void BM_PTHash_Query_String(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto corpus = make_string_keys(n);
    const PTHash<std::string_view> mphf(corpus.views.begin(), corpus.views.end(),
                                        MPHFConfig{3.0, 13374242ULL});
    const auto queries = make_queries(corpus.views, 555ULL);

    std::size_t qi = 0U;
    std::size_t acc = 0U;
    for (auto _ : state) {
        acc += mphf(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["bits_per_key"] = mphf.bits_per_key();
    state.counters["bytes"] = static_cast<double>(mphf.size_in_bytes());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_PTHash_Query_String)->Arg(10000)->Arg(1000000);

static void BM_RecSplit_Query_String(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto corpus = make_string_keys(n);
    const RecSplit<std::string_view> mphf(corpus.views.begin(), corpus.views.end(), 8U, 100U);
    const auto queries = make_queries(corpus.views, 555ULL);

    std::size_t qi = 0U;
    std::size_t acc = 0U;
    for (auto _ : state) {
        acc += mphf(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["bits_per_key"] = mphf.bits_per_key();
    state.counters["bytes"] = static_cast<double>(mphf.size_in_bytes());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_RecSplit_Query_String)->Arg(10000)->Arg(1000000);

static void BM_FlatHashMap_Lookup_String(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto corpus = make_string_keys(n);
    OpenAddressingFlatMap<std::string_view, std::uint64_t> flat(n);
    for (std::size_t i = 0U; i < n; ++i) {
        flat.insert(corpus.views[i], i);
    }
    const auto queries = make_queries(corpus.views, 555ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        acc += flat.find_unchecked(queries[qi]);
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    state.counters["total_bytes"] = static_cast<double>(flat.size_in_bytes() + corpus.arena.size());
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_FlatHashMap_Lookup_String)->Arg(10000)->Arg(1000000);

static void BM_UnorderedMap_Lookup_String(benchmark::State& state) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    const auto corpus = make_string_keys(n);
    std::unordered_map<std::string_view, std::uint64_t, XxHash3Hasher<std::string_view>> umap;
    umap.reserve(n);
    for (std::size_t i = 0U; i < n; ++i) {
        umap.emplace(corpus.views[i], i);
    }
    const auto queries = make_queries(corpus.views, 555ULL);

    std::size_t qi = 0U;
    std::uint64_t acc = 0ULL;
    for (auto _ : state) {
        auto it = umap.find(queries[qi]);
        acc += (it != umap.end()) ? it->second : 0ULL;
        qi = (qi + 1U) & (kQueryBatchSize - 1U);
    }
    benchmark::DoNotOptimize(acc);

    const std::size_t est_bytes =
        umap.bucket_count() * sizeof(void*) +
        n * (sizeof(std::string_view) + sizeof(std::uint64_t) + sizeof(void*) * 2U) +
        corpus.arena.size();
    state.counters["est_bytes"] = static_cast<double>(est_bytes);
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));
}
BENCHMARK(BM_UnorderedMap_Lookup_String)->Arg(10000)->Arg(1000000);

} // namespace

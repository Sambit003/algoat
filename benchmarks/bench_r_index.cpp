#include "algoat/succinct/fm_index.hpp"
#include "algoat/succinct/r_index.hpp"

#include <array>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

using algoat::succinct::FMIndex;
using algoat::succinct::RIndex;

std::string generate_repetitive_dna(std::size_t base_len, std::size_t copies,
                                    std::size_t mutations_per_copy, std::uint64_t seed = 42ULL) {
    constexpr std::array<char, 4> kBases = {'A', 'C', 'G', 'T'};
    std::mt19937_64 rng(seed);

    std::string base;
    base.reserve(base_len);
    for (std::size_t i = 0; i < base_len; ++i) {
        base.push_back(kBases[rng() & 3U]);
    }

    std::string corpus;
    corpus.reserve(base_len * copies);
    for (std::size_t c = 0; c < copies; ++c) {
        std::string copy = base;
        for (std::size_t m = 0; m < mutations_per_copy; ++m) {
            const std::size_t pos = rng() % base_len;
            copy[pos] = kBases[(rng() + 1U) & 3U];
        }
        corpus.append(copy);
    }
    return corpus;
}

const std::string& shared_repetitive_corpus() {
    // 50 mutated copies of a 100 KB DNA sequence (5 MB total, 0.05% mutation rate)
    static const std::string kCorpus = generate_repetitive_dna(100'000U, 50U, 50U, 20260182ULL);
    return kCorpus;
}

} // namespace

static void BM_RIndex_Construction_Repetitive(benchmark::State& state) {
    const std::size_t copies = static_cast<std::size_t>(state.range(0));
    const std::string text = generate_repetitive_dna(50'000U, copies, 25U);

    std::size_t runs = 0;
    std::size_t r_bytes = 0;
    for (auto _ : state) {
        RIndex idx{text};
        runs = idx.run_count();
        r_bytes = idx.size_in_bytes();
        benchmark::DoNotOptimize(idx);
    }
    const FMIndex fm{text};
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(text.size()));
    state.counters["runs"] = static_cast<double>(runs);
    state.counters["r_bytes_per_char"] =
        static_cast<double>(r_bytes) / static_cast<double>(text.size());
    state.counters["fm_bytes_per_char"] =
        static_cast<double>(fm.memory_usage_bytes()) / static_cast<double>(text.size());
}
BENCHMARK(BM_RIndex_Construction_Repetitive)->Arg(10)->Arg(50)->Arg(100);

static void BM_RIndex_Count_Repetitive5MB(benchmark::State& state) {
    const std::string& text = shared_repetitive_corpus();
    static const RIndex kIndex{text};

    const std::size_t pat_len = static_cast<std::size_t>(state.range(0));
    std::mt19937_64 rng(12345ULL);
    std::vector<std::string> patterns(1024U);
    for (auto& pat : patterns) {
        const std::size_t pos = rng() % (text.size() - pat_len);
        pat = text.substr(pos, pat_len);
    }

    std::size_t q_idx = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(kIndex.count(patterns[q_idx]));
        q_idx = (q_idx + 1U) & 1023U;
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()));
    state.counters["size_mb"] = static_cast<double>(kIndex.size_in_bytes()) / (1024.0 * 1024.0);
}
BENCHMARK(BM_RIndex_Count_Repetitive5MB)->Arg(10)->Arg(20)->Arg(50);

static void BM_RIndex_Locate_Repetitive5MB(benchmark::State& state) {
    const std::string& text = shared_repetitive_corpus();
    static const RIndex kIndex{text};

    const std::size_t pat_len = static_cast<std::size_t>(state.range(0));
    std::mt19937_64 rng(54321ULL);
    std::vector<std::string> patterns(512U);
    for (auto& pat : patterns) {
        const std::size_t pos = rng() % (text.size() - pat_len);
        pat = text.substr(pos, pat_len);
    }

    std::size_t q_idx = 0;
    std::size_t total_occ = 0;
    for (auto _ : state) {
        auto locs = kIndex.locate(patterns[q_idx]);
        total_occ += locs.size();
        benchmark::DoNotOptimize(locs.data());
        q_idx = (q_idx + 1U) & 511U;
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()));
    state.counters["avg_occ"] =
        static_cast<double>(total_occ) / static_cast<double>(state.iterations());
}
BENCHMARK(BM_RIndex_Locate_Repetitive5MB)->Arg(12)->Arg(20);

static void BM_RIndex_Extract_Repetitive5MB(benchmark::State& state) {
    const std::string& text = shared_repetitive_corpus();
    static const RIndex kIndex{text};

    const std::size_t len = static_cast<std::size_t>(state.range(0));
    std::mt19937_64 rng(9999ULL);
    std::vector<std::size_t> positions(1024U);
    for (std::size_t& pos : positions) {
        pos = rng() % (text.size() - len);
    }

    std::size_t q_idx = 0;
    for (auto _ : state) {
        std::string s = kIndex.extract(positions[q_idx], len);
        benchmark::DoNotOptimize(s.data());
        q_idx = (q_idx + 1U) & 1023U;
    }
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(len));
}
BENCHMARK(BM_RIndex_Extract_Repetitive5MB)->Arg(16)->Arg(64)->Arg(256);

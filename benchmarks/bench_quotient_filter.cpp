#include "algoat/sketches/quotient_filter.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>

using namespace algoat::sketches;

static void BM_QuotientFilter_Insert(benchmark::State& state) {
    constexpr std::size_t q = 18;     // 262,144 slots
    constexpr std::size_t n = 196608; // 75% load factor
    for (auto _ : state) {
        QuotientFilter<std::uint64_t, 8> qf(q);
        for (std::uint64_t i = 0; i < n; ++i) {
            bool ok = qf.insert(i);
            benchmark::DoNotOptimize(ok);
        }
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_QuotientFilter_Insert);

static void BM_QuotientFilter_Contains(benchmark::State& state) {
    constexpr std::size_t q = 18;
    constexpr std::size_t n = 196608;
    QuotientFilter<std::uint64_t, 8> qf(q);
    for (std::uint64_t i = 0; i < n; ++i) {
        (void)qf.insert(i * 2ULL);
    }

    std::uint64_t key = 0;
    for (auto _ : state) {
        bool res = qf.contains(key++);
        benchmark::DoNotOptimize(res);
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_QuotientFilter_Contains);

static void BM_QuotientFilter_Resize(benchmark::State& state) {
    constexpr std::size_t q = 16; // 65,536 -> 131,072 slots
    constexpr std::size_t n = 49152;
    QuotientFilter<std::uint64_t, 12> base(q);
    for (std::uint64_t i = 0; i < n; ++i) {
        (void)base.insert(i);
    }

    for (auto _ : state) {
        state.PauseTiming();
        auto qf = base;
        state.ResumeTiming();
        qf.resize(q + 1U);
        benchmark::DoNotOptimize(qf.occupied_slots());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_QuotientFilter_Resize);

static void BM_QuotientFilter_Merge(benchmark::State& state) {
    constexpr std::size_t q = 16;
    constexpr std::size_t n = 24576;
    QuotientFilter<std::uint64_t, 12> qf1_base(q);
    QuotientFilter<std::uint64_t, 12> qf2(q);
    for (std::uint64_t i = 0; i < n; ++i) {
        (void)qf1_base.insert(i * 2ULL);
        (void)qf2.insert(i * 2ULL + 1ULL);
    }

    for (auto _ : state) {
        state.PauseTiming();
        auto qf1 = qf1_base;
        state.ResumeTiming();
        qf1.merge(qf2);
        benchmark::DoNotOptimize(qf1.occupied_slots());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(2 * n));
}
BENCHMARK(BM_QuotientFilter_Merge);

static void BM_CountingQuotientFilter_InsertZipfian(benchmark::State& state) {
    constexpr std::size_t q = 16;
    constexpr std::size_t n = 40000;
    for (auto _ : state) {
        CountingQuotientFilter<std::uint64_t, 8> cqf(q);
        for (std::uint64_t i = 0; i < n; ++i) {
            // Heavy hitters on low keys, sparse tail on higher keys
            const std::uint64_t key = (i % 4 == 0) ? (i & 31ULL) : i;
            bool ok = cqf.insert(key);
            benchmark::DoNotOptimize(ok);
        }
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_CountingQuotientFilter_InsertZipfian);

static void BM_CountingQuotientFilter_Count(benchmark::State& state) {
    constexpr std::size_t q = 18;
    constexpr std::size_t n = 220000; // ~84% load factor
    CountingQuotientFilter<std::uint64_t, 8> cqf(q);
    for (std::uint64_t i = 0; i < n; ++i) {
        (void)cqf.insert(i * 2ULL, (i % 10 == 0) ? 50ULL : 1ULL);
    }

    std::uint64_t key = 0;
    for (auto _ : state) {
        std::uint64_t cnt = cqf.count(key++);
        benchmark::DoNotOptimize(cnt);
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_CountingQuotientFilter_Count);

static void BM_CountingQuotientFilter_Merge(benchmark::State& state) {
    constexpr std::size_t q = 16;
    constexpr std::size_t n = 24576;
    CountingQuotientFilter<std::uint64_t, 12> cqf1_base(q);
    CountingQuotientFilter<std::uint64_t, 12> cqf2(q);
    for (std::uint64_t i = 0; i < n; ++i) {
        (void)cqf1_base.insert(i, (i % 8) + 1ULL);
        (void)cqf2.insert(i + n / 2, (i % 5) + 1ULL);
    }

    for (auto _ : state) {
        state.PauseTiming();
        auto cqf1 = cqf1_base;
        state.ResumeTiming();
        cqf1.merge(cqf2);
        benchmark::DoNotOptimize(cqf1.total_count());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(2 * n));
}
BENCHMARK(BM_CountingQuotientFilter_Merge);

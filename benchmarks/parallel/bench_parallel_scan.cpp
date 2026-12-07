#include "algoat/parallel/parallel_scan.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <span>
#include <vector>

namespace {

using algoat::parallel::parallel_filter;
using algoat::parallel::parallel_scan;
using algoat::parallel::parallel_scan_copy;
using algoat::parallel::ScanType;

std::vector<std::int64_t> make_input(std::size_t n) {
    std::vector<std::int64_t> data(n);
    for (std::size_t i = 0U; i < n; ++i) {
        data[i] = static_cast<std::int64_t>((i & 15U) + 1U);
    }
    return data;
}

void BM_StdInclusiveScan_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    std::vector<std::int64_t> dst(n);
    for (auto _ : state) {
        std::inclusive_scan(src.begin(), src.end(), dst.begin());
        benchmark::DoNotOptimize(dst.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t) * 2U));
}

void BM_AlgoatParallelScanInclusive_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    auto buf = make_input(n);
    for (auto _ : state) {
        parallel_scan(buf.begin(), buf.end(), std::plus<>{}, 0LL, ScanType::Inclusive);
        benchmark::DoNotOptimize(buf.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t) * 2U));
}

void BM_StdExclusiveScan_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    std::vector<std::int64_t> dst(n);
    for (auto _ : state) {
        std::exclusive_scan(src.begin(), src.end(), dst.begin(), 0LL);
        benchmark::DoNotOptimize(dst.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t) * 2U));
}

void BM_AlgoatParallelScanCopyExclusive_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    std::vector<std::int64_t> dst(n);
    for (auto _ : state) {
        parallel_scan_copy(src.begin(), src.end(), dst.begin(), std::plus<>{}, 0LL,
                           ScanType::Exclusive);
        benchmark::DoNotOptimize(dst.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t) * 2U));
}

void BM_StdCopyIf_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    auto pred = [](std::int64_t x) { return (x & 1LL) == 0LL; };
    for (auto _ : state) {
        std::vector<std::int64_t> out;
        out.reserve(n / 2U);
        std::copy_if(src.begin(), src.end(), std::back_inserter(out), pred);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t)));
}

void BM_AlgoatParallelFilter_I64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    auto pred = [](std::int64_t x) { return (x & 1LL) == 0LL; };
    for (auto _ : state) {
        auto out = parallel_filter(std::span<const std::int64_t>{src}, pred);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::int64_t)));
}

BENCHMARK(BM_StdInclusiveScan_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelScanInclusive_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_StdExclusiveScan_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelScanCopyExclusive_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_StdCopyIf_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelFilter_I64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Unit(benchmark::kMillisecond);

} // namespace

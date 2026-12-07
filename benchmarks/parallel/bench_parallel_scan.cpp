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

std::vector<std::uint64_t> make_input(std::size_t n) {
    std::vector<std::uint64_t> data(n);
    for (std::size_t i = 0U; i < n; ++i) {
        data[i] = static_cast<std::uint64_t>((i & 15U) + 1U);
    }
    return data;
}

void BM_StdInclusiveScanInPlace_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    auto buf = make_input(n);
    for (auto _ : state) {
        std::inclusive_scan(buf.begin(), buf.end(), buf.begin());
        benchmark::DoNotOptimize(buf.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t) * 2U));
}

void BM_AlgoatParallelScanInPlace_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    auto buf = make_input(n);
    for (auto _ : state) {
        parallel_scan(buf.begin(), buf.end(), std::plus<>{}, std::uint64_t{0U},
                      ScanType::Inclusive);
        benchmark::DoNotOptimize(buf.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t) * 2U));
}

void BM_StdExclusiveScanCopy_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    std::vector<std::uint64_t> dst(n);
    for (auto _ : state) {
        std::exclusive_scan(src.begin(), src.end(), dst.begin(), std::uint64_t{0U});
        benchmark::DoNotOptimize(dst.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t) * 2U));
}

void BM_AlgoatParallelScanCopyExclusive_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    std::vector<std::uint64_t> dst(n);
    for (auto _ : state) {
        parallel_scan_copy(src.begin(), src.end(), dst.begin(), std::plus<>{}, std::uint64_t{0U},
                           ScanType::Exclusive);
        benchmark::DoNotOptimize(dst.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t) * 2U));
}

void BM_StdCopyIf_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    auto pred = [](std::uint64_t x) { return (x & 1ULL) == 0ULL; };
    for (auto _ : state) {
        std::vector<std::uint64_t> out;
        std::copy_if(src.begin(), src.end(), std::back_inserter(out), pred);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t)));
}

void BM_AlgoatParallelFilter_U64(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto src = make_input(n);
    auto pred = [](std::uint64_t x) { return (x & 1ULL) == 0ULL; };
    for (auto _ : state) {
        auto out = parallel_filter(std::span<const std::uint64_t>{src}, pred);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
    state.SetBytesProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n * sizeof(std::uint64_t)));
}

BENCHMARK(BM_StdInclusiveScanInPlace_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelScanInPlace_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_StdExclusiveScanCopy_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelScanCopyExclusive_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Arg(100000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_StdCopyIf_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_AlgoatParallelFilter_U64)
    ->Arg(100000)
    ->Arg(1000000)
    ->Arg(10000000)
    ->Unit(benchmark::kMillisecond);

} // namespace

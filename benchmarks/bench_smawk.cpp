#include "algoat/dp/smawk.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

// Implicit Monge matrix oracle: A[r, c] = (c - r)^2 + 3*r - 5*c.
// Mixed second difference: A[i+1,j+1] + A[i,j] - A[i+1,j] - A[i,j+1] = -2 <= 0 (strictly Monge).
inline std::int64_t implicit_quadratic_oracle(std::size_t r, std::size_t c) noexcept {
    const auto dr = static_cast<std::int64_t>(r);
    const auto dc = static_cast<std::int64_t>(c);
    const std::int64_t diff = dc - dr;
    return diff * diff + 3 * dr - 5 * dc;
}

void BM_Smawk_Square(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    for (auto _ : state) {
        auto minima = algoat::dp::smawk(n, n, implicit_quadratic_oracle);
        benchmark::DoNotOptimize(minima.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}
BENCHMARK(BM_Smawk_Square)->Arg(1000)->Arg(10000)->Arg(100000)->Arg(1000000);

void BM_Smawk_Rectangular(benchmark::State& state) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const auto cols = static_cast<std::size_t>(state.range(1));
    for (auto _ : state) {
        auto minima = algoat::dp::smawk(rows, cols, implicit_quadratic_oracle);
        benchmark::DoNotOptimize(minima.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(rows + cols));
}
BENCHMARK(BM_Smawk_Rectangular)->Args({1000, 1000000})->Args({1000000, 1000});

void BM_MongeDp1D_GalilPark(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    auto cost = [](std::size_t j, std::size_t i) noexcept -> std::int64_t {
        const auto d = static_cast<std::int64_t>(i - j);
        return d * d + 100;
    };
    for (auto _ : state) {
        auto dp = algoat::dp::monge_dp_1d(n, cost, std::int64_t{0});
        benchmark::DoNotOptimize(dp.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}
BENCHMARK(BM_MongeDp1D_GalilPark)->Arg(1000)->Arg(10000)->Arg(100000)->Arg(1000000);

void BM_MongeDp1D_NaiveQuadratic(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    auto cost = [](std::size_t j, std::size_t i) noexcept -> std::int64_t {
        const auto d = static_cast<std::int64_t>(i - j);
        return d * d + 100;
    };
    for (auto _ : state) {
        std::vector<std::int64_t> dp(n, 0);
        for (std::size_t i = 1; i < n; ++i) {
            std::int64_t best = dp[0] + cost(0, i);
            for (std::size_t j = 1; j < i; ++j) {
                const std::int64_t cand = dp[j] + cost(j, i);
                if (cand < best) {
                    best = cand;
                }
            }
            dp[i] = best;
        }
        benchmark::DoNotOptimize(dp.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}
BENCHMARK(BM_MongeDp1D_NaiveQuadratic)->Arg(1000)->Arg(4000);

} // namespace

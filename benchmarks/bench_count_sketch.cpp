#include "algoat/sketches/count_min.hpp"
#include "algoat/sketches/count_sketch.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <vector>

namespace {

using namespace algoat::sketches;

std::vector<uint64_t> generate_zipf_stream(std::size_t n, std::size_t universe, double alpha,
                                           uint64_t seed) {
    std::vector<double> cdf(universe);
    double sum = 0.0;
    for (std::size_t i = 1; i <= universe; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i), alpha);
        cdf[i - 1] = sum;
    }
    for (double& v : cdf) {
        v /= sum;
    }

    std::vector<uint64_t> stream(n);
    uint64_t rng = seed;
    for (std::size_t i = 0; i < n; ++i) {
        rng = detail::splitmix64(rng);
        const double u =
            static_cast<double>(rng & 0xFFFFFFFFULL) / static_cast<double>(0x100000000ULL);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        stream[i] = static_cast<uint64_t>(std::distance(cdf.begin(), it) + 1);
    }
    return stream;
}

void BM_CountSketch_Update_Zipf(benchmark::State& state) {
    constexpr std::size_t kStreamSize = 100000;
    const auto stream = generate_zipf_stream(kStreamSize, 10000, 1.2, 0x12345678ULL);
    CountSketch<uint64_t, 5, 2048> cs;

    for (auto _ : state) {
        cs.clear();
        for (uint64_t k : stream) {
            cs.update(k, 1);
        }
        benchmark::DoNotOptimize(cs.estimate(stream[0]));
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(kStreamSize));
}
BENCHMARK(BM_CountSketch_Update_Zipf);

void BM_CountMin_Update_Zipf(benchmark::State& state) {
    constexpr std::size_t kStreamSize = 100000;
    const auto stream = generate_zipf_stream(kStreamSize, 10000, 1.2, 0x12345678ULL);
    CountMinSketch<uint64_t, uint32_t> cms(std::exp(1.0) / 2048.0, std::exp(-4.5), false);

    for (auto _ : state) {
        cms.clear();
        for (uint64_t k : stream) {
            cms.add(k, 1);
        }
        benchmark::DoNotOptimize(cms.estimate(stream[0]));
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(kStreamSize));
}
BENCHMARK(BM_CountMin_Update_Zipf);

void BM_CountSketch_Estimate_Depth5(benchmark::State& state) {
    const auto stream = generate_zipf_stream(100000, 10000, 1.2, 0xABCDEF01ULL);
    CountSketch<uint64_t, 5, 2048> cs;
    for (uint64_t k : stream) {
        cs.update(k, 1);
    }

    std::size_t idx = 0;
    for (auto _ : state) {
        int64_t est = cs.estimate(stream[idx]);
        benchmark::DoNotOptimize(est);
        idx = (idx + 1 == stream.size()) ? 0 : idx + 1;
    }
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_CountSketch_Estimate_Depth5);

void BM_CountSketch_Merge_Simd(benchmark::State& state) {
    CountSketch<uint64_t, 5, 2048> a;
    CountSketch<uint64_t, 5, 2048> b;
    for (uint64_t k = 1; k <= 5000; ++k) {
        a.update(k, static_cast<int64_t>(k));
        b.update(k + 2500, -static_cast<int64_t>(k));
    }

    for (auto _ : state) {
        CountSketch<uint64_t, 5, 2048> copy = a;
        copy.merge(b);
        benchmark::DoNotOptimize(copy);
    }
    state.SetBytesProcessed(state.iterations() *
                            static_cast<int64_t>(CountSketch<uint64_t, 5, 2048>::memory_bytes()));
}
BENCHMARK(BM_CountSketch_Merge_Simd);

void BM_CountSketch_EstimateF2(benchmark::State& state) {
    const auto stream = generate_zipf_stream(100000, 10000, 1.2, 0x5555AAAAULL);
    CountSketch<uint64_t, 5, 2048> cs;
    for (uint64_t k : stream) {
        cs.update(k, 1);
    }

    for (auto _ : state) {
        double f2 = cs.estimate_f2();
        benchmark::DoNotOptimize(f2);
    }
    state.SetBytesProcessed(state.iterations() *
                            static_cast<int64_t>(CountSketch<uint64_t, 5, 2048>::memory_bytes()));
}
BENCHMARK(BM_CountSketch_EstimateF2);

void BM_CountSketch_InnerProduct(benchmark::State& state) {
    const auto stream_a = generate_zipf_stream(100000, 10000, 1.2, 0x11112222ULL);
    const auto stream_b = generate_zipf_stream(100000, 10000, 1.2, 0x33334444ULL);
    CountSketch<uint64_t, 5, 2048> a;
    CountSketch<uint64_t, 5, 2048> b;
    for (uint64_t k : stream_a) {
        a.update(k, 1);
    }
    for (uint64_t k : stream_b) {
        b.update(k, 1);
    }

    for (auto _ : state) {
        double ip = a.inner_product(b);
        benchmark::DoNotOptimize(ip);
    }
    state.SetBytesProcessed(state.iterations() * 2 *
                            static_cast<int64_t>(CountSketch<uint64_t, 5, 2048>::memory_bytes()));
}
BENCHMARK(BM_CountSketch_InnerProduct);

} // namespace

#include "algoat/ann/product_quantizer.hpp"

#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

using algoat::ann::PQConfig;
using algoat::ann::ProductQuantizer;

std::vector<float> make_vectors(std::size_t n, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> data(n * dim);
    for (float& v : data) {
        v = dist(rng);
    }
    return data;
}

void BM_PQ_Train_100K_D128_M16(benchmark::State& state) {
    constexpr std::size_t kN = 100000U;
    constexpr std::size_t kDim = 128U;
    const auto data = make_vectors(kN, kDim, 42ULL);

    for (auto _ : state) {
        ProductQuantizer pq(kDim, PQConfig{16U, 256U, 25U, 42ULL});
        pq.train(data, kN);
        bool trained = pq.is_trained();
        benchmark::DoNotOptimize(trained);
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(kN));
}

void BM_PQ_EncodeBatch_D128_M16(benchmark::State& state) {
    constexpr std::size_t kTrainN = 4096U;
    constexpr std::size_t kN = 100000U;
    constexpr std::size_t kDim = 128U;
    constexpr std::size_t kM = 16U;

    const auto data = make_vectors(kN, kDim, 77ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, 256U, 15U, 42ULL});
    pq.train(std::span<const float>{data.data(), kTrainN * kDim}, kTrainN);
    std::vector<std::uint8_t> codes(kN * kM);

    for (auto _ : state) {
        pq.encode_batch(data, kN, codes);
        benchmark::DoNotOptimize(codes.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(kN));
}

void BM_BruteForce_L2_D128(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    constexpr std::size_t kDim = 128U;
    const auto data = make_vectors(n, kDim, 123ULL);
    const auto query = make_vectors(1U, kDim, 456ULL);
    std::vector<float> out(n);

    for (auto _ : state) {
        for (std::size_t i = 0U; i < n; ++i) {
            out[i] = algoat::ann::detail::l2_sqr(query.data(), data.data() + i * kDim, kDim);
        }
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}

void BM_PQ_ADC_SingleCore_D128_M16(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    constexpr std::size_t kDim = 128U;
    constexpr std::size_t kM = 16U;

    const auto train_data = make_vectors(2048U, kDim, 10ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, 256U, 10U, 42ULL});
    pq.train(train_data, 2048U);

    std::vector<std::uint8_t> codes(n * kM);
    for (std::size_t i = 0U; i < codes.size(); ++i) {
        codes[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
    }

    const auto query = make_vectors(1U, kDim, 456ULL);
    const auto table = pq.precompute_adc_table(query);
    std::vector<float> out(n);

    for (auto _ : state) {
        table.distance_to_codes(codes, n, out);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}

void BM_PQ_QuickADC_4Bit_D128_M16(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    constexpr std::size_t kDim = 128U;
    constexpr std::size_t kM = 16U;

    const auto train_data = make_vectors(1024U, kDim, 10ULL);
    ProductQuantizer pq(kDim, PQConfig{kM, 16U, 10U, 42ULL});
    pq.train(train_data, 1024U);

    std::vector<std::uint8_t> codes(n * kM);
    for (std::size_t i = 0U; i < codes.size(); ++i) {
        codes[i] = static_cast<std::uint8_t>((i * 13U + 5U) & 0x0FU);
    }

    const auto query = make_vectors(1U, kDim, 456ULL);
    const auto table = pq.precompute_adc_table(query);
    std::vector<float> out(n);

    for (auto _ : state) {
        table.distance_to_codes_quick_adc(codes, n, out);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                            static_cast<std::int64_t>(n));
}

BENCHMARK(BM_PQ_Train_100K_D128_M16)->Iterations(1)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_PQ_EncodeBatch_D128_M16)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_BruteForce_L2_D128)->Arg(100000)->Arg(1000000)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_PQ_ADC_SingleCore_D128_M16)->Arg(100000)->Arg(1000000)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_PQ_QuickADC_4Bit_D128_M16)->Arg(100000)->Arg(1000000)->Unit(benchmark::kMillisecond);

} // namespace

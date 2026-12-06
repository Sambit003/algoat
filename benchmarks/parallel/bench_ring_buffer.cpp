#include "algoat/parallel/ring_buffer.hpp"

#include <atomic>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <queue>
#include <span>
#include <thread>
#include <vector>

namespace {

using algoat::parallel::MPMCQueue;
using algoat::parallel::SPSCQueue;

void BM_SPSC_SingleItemPushPopLatency(benchmark::State& state) {
    SPSCQueue<std::uint64_t, 1024> q;
    std::uint64_t val = 0;
    std::uint64_t out = 0;

    for (auto _ : state) {
        benchmark::DoNotOptimize(q.try_push(++val));
        benchmark::DoNotOptimize(q.try_pop(out));
        benchmark::DoNotOptimize(out);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_MPMC_SingleItemPushPopLatency(benchmark::State& state) {
    MPMCQueue<std::uint64_t> q(1024);
    std::uint64_t val = 0;
    std::uint64_t out = 0;

    for (auto _ : state) {
        benchmark::DoNotOptimize(q.try_push(++val));
        benchmark::DoNotOptimize(q.try_pop(out));
        benchmark::DoNotOptimize(out);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_MutexQueue_SingleItemPushPopLatency(benchmark::State& state) {
    std::mutex mtx;
    std::queue<std::uint64_t> q;
    std::uint64_t val = 0;
    std::uint64_t out = 0;

    for (auto _ : state) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            q.push(++val);
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            out = q.front();
            q.pop();
        }
        benchmark::DoNotOptimize(out);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_SPSC_BulkTransfer(benchmark::State& state) {
    const auto batch_size = static_cast<std::size_t>(state.range(0));
    SPSCQueue<std::uint64_t, 4096> q;
    std::vector<std::uint64_t> in(batch_size, 42ULL);
    std::vector<std::uint64_t> out(batch_size, 0ULL);

    for (auto _ : state) {
        std::size_t pushed = q.push_bulk(std::span<const std::uint64_t>{in});
        std::size_t popped = q.pop_bulk(std::span<std::uint64_t>{out});
        benchmark::DoNotOptimize(pushed);
        benchmark::DoNotOptimize(popped);
        auto* out_ptr = out.data();
        benchmark::DoNotOptimize(out_ptr);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(batch_size));
    state.SetBytesProcessed(state.iterations() *
                            static_cast<std::int64_t>(batch_size * sizeof(std::uint64_t)));
}

void BM_SPSC_TwoThreadThroughput(benchmark::State& state) {
    constexpr std::uint64_t kBatchItems = 100'000ULL;
    SPSCQueue<std::uint64_t, 65536> q;

    for (auto _ : state) {
        std::thread producer([&]() {
            for (std::uint64_t i = 0; i < kBatchItems; ++i) {
                while (!q.try_push(i)) {
                }
            }
        });
        std::thread consumer([&]() {
            std::uint64_t out = 0;
            for (std::uint64_t i = 0; i < kBatchItems; ++i) {
                while (!q.try_pop(out)) {
                }
            }
            benchmark::DoNotOptimize(out);
        });
        producer.join();
        consumer.join();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kBatchItems));
}

void BM_MPMC_MultiThreadThroughput(benchmark::State& state) {
    const auto pairs = static_cast<std::size_t>(state.range(0));
    constexpr std::uint64_t kPerProducer = 50'000ULL;
    MPMCQueue<std::uint64_t> q(65536);

    for (auto _ : state) {
        std::vector<std::thread> threads;
        threads.reserve(pairs * 2);
        for (std::size_t p = 0; p < pairs; ++p) {
            threads.emplace_back([&, p]() {
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    while (!q.try_push((p << 32U) | i)) {
                    }
                }
            });
            threads.emplace_back([&]() {
                std::uint64_t out = 0;
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    while (!q.try_pop(out)) {
                    }
                }
                benchmark::DoNotOptimize(out);
            });
        }
        for (auto& t : threads) {
            t.join();
        }
    }
    state.SetItemsProcessed(state.iterations() *
                            static_cast<std::int64_t>(pairs * kPerProducer));
}

void BM_MutexQueue_MultiThreadThroughput(benchmark::State& state) {
    const auto pairs = static_cast<std::size_t>(state.range(0));
    constexpr std::uint64_t kPerProducer = 50'000ULL;
    std::mutex mtx;
    std::queue<std::uint64_t> q;

    for (auto _ : state) {
        std::vector<std::thread> threads;
        threads.reserve(pairs * 2);
        for (std::size_t p = 0; p < pairs; ++p) {
            threads.emplace_back([&, p]() {
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    std::lock_guard<std::mutex> lock(mtx);
                    q.push((p << 32U) | i);
                }
            });
            threads.emplace_back([&]() {
                std::uint64_t popped = 0;
                std::uint64_t out = 0;
                while (popped < kPerProducer) {
                    std::lock_guard<std::mutex> lock(mtx);
                    if (!q.empty()) {
                        out = q.front();
                        q.pop();
                        ++popped;
                    }
                }
                benchmark::DoNotOptimize(out);
            });
        }
        for (auto& t : threads) {
            t.join();
        }
    }
    state.SetItemsProcessed(state.iterations() *
                            static_cast<std::int64_t>(pairs * kPerProducer));
}

BENCHMARK(BM_SPSC_SingleItemPushPopLatency);
BENCHMARK(BM_MPMC_SingleItemPushPopLatency);
BENCHMARK(BM_MutexQueue_SingleItemPushPopLatency);
BENCHMARK(BM_SPSC_BulkTransfer)->Arg(64)->Arg(256)->Arg(1024);
BENCHMARK(BM_SPSC_TwoThreadThroughput)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MPMC_MultiThreadThroughput)->Arg(2)->Arg(4)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MutexQueue_MultiThreadThroughput)->Arg(2)->Arg(4)->Unit(benchmark::kMillisecond);

} // namespace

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

// Uncontended single-thread L1-hot push+pop latency
void BM_SPSC_SingleThreadPushPopLatency(benchmark::State& state) {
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

void BM_MPMC_SingleThreadPushPopLatency(benchmark::State& state) {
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

void BM_MutexQueue_SingleThreadPushPopLatency(benchmark::State& state) {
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

// Cross-core 2-thread ping-pong latency (measures one-way RTT/2 over two persistent SPSC queues)
void BM_SPSC_TwoThreadPingPongLatency(benchmark::State& state) {
    SPSCQueue<std::uint64_t, 64> req;
    SPSCQueue<std::uint64_t, 64> resp;
    std::atomic<bool> stop{false};

    std::thread echo_thread([&]() {
        std::uint64_t v = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (req.try_pop(v)) {
                while (!resp.try_push(v)) {
                }
            }
        }
    });

    std::uint64_t token = 0;
    std::uint64_t reply = 0;
    for (auto _ : state) {
        while (!req.try_push(++token)) {
        }
        while (!resp.try_pop(reply)) {
        }
        benchmark::DoNotOptimize(reply);
    }

    stop.store(true, std::memory_order_relaxed);
    echo_thread.join();
    // Each iteration is one round-trip (2 one-way transfers)
    state.SetItemsProcessed(state.iterations() * 2);
}

// Persistent 2-thread SPSC throughput (no OS thread spawn/join inside timed loop)
void BM_SPSC_TwoThreadThroughput(benchmark::State& state) {
    constexpr std::uint64_t kBatchItems = 100'000ULL;
    SPSCQueue<std::uint64_t, 65536> q;
    std::atomic<std::uint64_t> start_round{0};
    std::atomic<std::uint64_t> done_round{0};
    std::atomic<bool> stop{false};

    std::thread consumer([&]() {
        std::uint64_t expected_round = 1;
        std::uint64_t out = 0;
        while (true) {
            while (start_round.load(std::memory_order_acquire) < expected_round) {
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                std::this_thread::yield();
            }
            for (std::uint64_t i = 0; i < kBatchItems; ++i) {
                while (!q.try_pop(out)) {
                }
            }
            benchmark::DoNotOptimize(out);
            done_round.store(expected_round, std::memory_order_release);
            ++expected_round;
        }
    });

    std::uint64_t round = 0;
    for (auto _ : state) {
        ++round;
        start_round.store(round, std::memory_order_release);
        for (std::uint64_t i = 0; i < kBatchItems; ++i) {
            while (!q.try_push(i)) {
            }
        }
        while (done_round.load(std::memory_order_acquire) < round) {
        }
    }

    stop.store(true, std::memory_order_release);
    consumer.join();
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kBatchItems));
}

// Persistent multi-thread MPMC throughput (no OS thread spawn/join inside timed loop)
void BM_MPMC_MultiThreadThroughput(benchmark::State& state) {
    const auto pairs = static_cast<std::size_t>(state.range(0));
    const std::size_t total_workers = pairs * 2;
    constexpr std::uint64_t kPerProducer = 50'000ULL;
    MPMCQueue<std::uint64_t> q(65536);

    std::atomic<std::uint64_t> start_round{0};
    std::atomic<std::size_t> done_count{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> workers;
    workers.reserve(total_workers);
    for (std::size_t p = 0; p < pairs; ++p) {
        workers.emplace_back([&, p]() {
            std::uint64_t expected_round = 1;
            while (true) {
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    std::this_thread::yield();
                }
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    while (!q.try_push((p << 32U) | i)) {
                    }
                }
                done_count.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
        workers.emplace_back([&]() {
            std::uint64_t expected_round = 1;
            std::uint64_t out = 0;
            while (true) {
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    std::this_thread::yield();
                }
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    while (!q.try_pop(out)) {
                    }
                }
                benchmark::DoNotOptimize(out);
                done_count.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
    }

    std::uint64_t round = 0;
    for (auto _ : state) {
        done_count.store(0, std::memory_order_relaxed);
        ++round;
        start_round.store(round, std::memory_order_release);
        while (done_count.load(std::memory_order_acquire) < total_workers) {
            std::this_thread::yield();
        }
    }

    stop.store(true, std::memory_order_release);
    for (auto& t : workers) {
        t.join();
    }
    state.SetItemsProcessed(state.iterations() *
                            static_cast<std::int64_t>(pairs * kPerProducer));
}

// Persistent multi-thread std::mutex + std::queue baseline
void BM_MutexQueue_MultiThreadThroughput(benchmark::State& state) {
    const auto pairs = static_cast<std::size_t>(state.range(0));
    const std::size_t total_workers = pairs * 2;
    constexpr std::uint64_t kPerProducer = 50'000ULL;
    std::mutex mtx;
    std::queue<std::uint64_t> q;

    std::atomic<std::uint64_t> start_round{0};
    std::atomic<std::size_t> done_count{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> workers;
    workers.reserve(total_workers);
    for (std::size_t p = 0; p < pairs; ++p) {
        workers.emplace_back([&, p]() {
            std::uint64_t expected_round = 1;
            while (true) {
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    std::this_thread::yield();
                }
                for (std::uint64_t i = 0; i < kPerProducer; ++i) {
                    std::lock_guard<std::mutex> lock(mtx);
                    q.push((p << 32U) | i);
                }
                done_count.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
        workers.emplace_back([&]() {
            std::uint64_t expected_round = 1;
            std::uint64_t out = 0;
            while (true) {
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    std::this_thread::yield();
                }
                std::uint64_t popped = 0;
                while (popped < kPerProducer) {
                    std::lock_guard<std::mutex> lock(mtx);
                    if (!q.empty()) {
                        out = q.front();
                        q.pop();
                        ++popped;
                    }
                }
                benchmark::DoNotOptimize(out);
                done_count.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
    }

    std::uint64_t round = 0;
    for (auto _ : state) {
        done_count.store(0, std::memory_order_relaxed);
        ++round;
        start_round.store(round, std::memory_order_release);
        while (done_count.load(std::memory_order_acquire) < total_workers) {
            std::this_thread::yield();
        }
    }

    stop.store(true, std::memory_order_release);
    for (auto& t : workers) {
        t.join();
    }
    state.SetItemsProcessed(state.iterations() *
                            static_cast<std::int64_t>(pairs * kPerProducer));
}

BENCHMARK(BM_SPSC_SingleThreadPushPopLatency);
BENCHMARK(BM_MPMC_SingleThreadPushPopLatency);
BENCHMARK(BM_MutexQueue_SingleThreadPushPopLatency);
BENCHMARK(BM_SPSC_BulkTransfer)->Arg(64)->Arg(256)->Arg(1024);
BENCHMARK(BM_SPSC_TwoThreadPingPongLatency);
BENCHMARK(BM_SPSC_TwoThreadThroughput)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MPMC_MultiThreadThroughput)->Arg(2)->Arg(4)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MutexQueue_MultiThreadThroughput)->Arg(2)->Arg(4)->Unit(benchmark::kMillisecond);

} // namespace

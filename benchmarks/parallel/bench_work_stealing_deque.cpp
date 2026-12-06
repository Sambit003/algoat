#include "algoat/parallel/work_stealing_deque.hpp"

#include <atomic>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using algoat::parallel::StealBackoff;
using algoat::parallel::WorkStealingDeque;

struct BoxedPayload {
    std::uint64_t words[4]{};
    explicit BoxedPayload(std::uint64_t v = 0) noexcept : words{v, v + 1, v + 2, v + 3} {}
    BoxedPayload(const BoxedPayload&) noexcept = default;
    BoxedPayload(BoxedPayload&&) noexcept = default;
    BoxedPayload& operator=(const BoxedPayload&) noexcept = default;
    BoxedPayload& operator=(BoxedPayload&&) noexcept = default;
    ~BoxedPayload() noexcept = default;
};

// Uncontended owner-thread push_bottom + pop_bottom latency (when >= 1 item stays buffered so
// pop_bottom takes the common uncontested t < b fast path, matching steady-state worker depth).
void BM_WSD_OwnerUncontestedPushPopLatency(benchmark::State& state) {
    WorkStealingDeque<std::uint64_t> dq(1024);
    dq.push_bottom(0ULL); // Keep 1 sentinel item so pop_bottom executes common t < b path
    std::uint64_t val = 1ULL;

    for (auto _ : state) {
        dq.push_bottom(++val);
        auto popped = dq.pop_bottom();
        benchmark::DoNotOptimize(popped);
    }
    state.SetItemsProcessed(state.iterations());
}

// Single-element empty->1->empty owner push_bottom + pop_bottom latency (includes last-item CAS)
void BM_WSD_OwnerLastItemPushPopLatency(benchmark::State& state) {
    WorkStealingDeque<std::uint64_t> dq(1024);
    std::uint64_t val = 0ULL;

    for (auto _ : state) {
        dq.push_bottom(++val);
        auto popped = dq.pop_bottom();
        benchmark::DoNotOptimize(popped);
    }
    state.SetItemsProcessed(state.iterations());
}

// Tier-2 slab-recycled non-trivial 32-byte payload owner push+pop latency (0 heap allocs/op)
void BM_WSD_BoxedPoolOwnerPushPopLatency(benchmark::State& state) {
    WorkStealingDeque<BoxedPayload> dq(1024);
    dq.emplace_bottom(0ULL);
    std::uint64_t val = 1ULL;

    for (auto _ : state) {
        dq.emplace_bottom(++val);
        auto popped = dq.pop_bottom();
        benchmark::DoNotOptimize(popped);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_MutexDeque_OwnerPushPopLatency(benchmark::State& state) {
    std::mutex mtx;
    std::deque<std::uint64_t> dq;
    dq.push_back(0ULL);
    std::uint64_t val = 1ULL;

    for (auto _ : state) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            dq.push_back(++val);
        }
        std::uint64_t out = 0;
        {
            std::lock_guard<std::mutex> lock(mtx);
            out = dq.back();
            dq.pop_back();
        }
        benchmark::DoNotOptimize(out);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_WSD_OwnerLifoBurst(benchmark::State& state) {
    const auto burst = static_cast<std::size_t>(state.range(0));
    WorkStealingDeque<std::uint64_t> dq(burst * 2U);

    for (auto _ : state) {
        for (std::size_t i = 0; i < burst; ++i) {
            dq.push_bottom(i);
        }
        for (std::size_t i = 0; i < burst; ++i) {
            auto v = dq.pop_bottom();
            benchmark::DoNotOptimize(v);
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(burst));
}

// Persistent 1-owner + N-thief throughput (no thread spawn/join inside timed loop)
void BM_WSD_OneOwnerMultiThiefThroughput(benchmark::State& state) {
    const auto num_thieves = static_cast<std::size_t>(state.range(0));
    constexpr std::uint64_t kTasksPerRound = 100'000ULL;
    WorkStealingDeque<std::uint64_t> dq(65536);

    std::atomic<std::uint64_t> start_round{0};
    std::atomic<bool> owner_pushed_all{false};
    std::atomic<std::size_t> finished_thieves{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> thieves;
    thieves.reserve(num_thieves);
    for (std::size_t t = 0; t < num_thieves; ++t) {
        thieves.emplace_back([&]() {
            std::uint64_t expected_round = 1;
            while (true) {
                StealBackoff wait_backoff;
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    wait_backoff.pause();
                }

                StealBackoff steal_backoff;
                while (true) {
                    if (!dq.empty()) {
                        if (auto v = dq.steal_top()) {
                            steal_backoff.reset();
                            benchmark::DoNotOptimize(v);
                            continue;
                        }
                    }
                    if (owner_pushed_all.load(std::memory_order_acquire) && dq.empty()) {
                        break;
                    }
                    steal_backoff.pause();
                }

                finished_thieves.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
    }

    std::uint64_t round = 0;
    for (auto _ : state) {
        owner_pushed_all.store(false, std::memory_order_relaxed);
        finished_thieves.store(0, std::memory_order_relaxed);
        ++round;
        start_round.store(round, std::memory_order_release);

        for (std::uint64_t i = 0; i < kTasksPerRound; ++i) {
            dq.push_bottom(i);
            if ((i & 7ULL) == 0ULL) {
                auto own = dq.pop_bottom();
                benchmark::DoNotOptimize(own);
            }
        }
        while (auto own = dq.pop_bottom()) {
            benchmark::DoNotOptimize(own);
        }
        owner_pushed_all.store(true, std::memory_order_release);

        StealBackoff join_backoff;
        while (finished_thieves.load(std::memory_order_acquire) < num_thieves) {
            join_backoff.pause();
        }
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : thieves) {
        th.join();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kTasksPerRound));
}

void BM_MutexDeque_OneOwnerMultiThiefThroughput(benchmark::State& state) {
    const auto num_thieves = static_cast<std::size_t>(state.range(0));
    constexpr std::uint64_t kTasksPerRound = 100'000ULL;
    std::mutex mtx;
    std::deque<std::uint64_t> dq;

    std::atomic<std::uint64_t> start_round{0};
    std::atomic<bool> owner_pushed_all{false};
    std::atomic<std::size_t> finished_thieves{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> thieves;
    thieves.reserve(num_thieves);
    for (std::size_t t = 0; t < num_thieves; ++t) {
        thieves.emplace_back([&]() {
            std::uint64_t expected_round = 1;
            while (true) {
                StealBackoff wait_backoff;
                while (start_round.load(std::memory_order_acquire) < expected_round) {
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    wait_backoff.pause();
                }

                StealBackoff steal_backoff;
                while (true) {
                    std::uint64_t v = 0;
                    bool got = false;
                    {
                        std::lock_guard<std::mutex> lock(mtx);
                        if (!dq.empty()) {
                            v = dq.front();
                            dq.pop_front();
                            got = true;
                        }
                    }
                    if (got) {
                        steal_backoff.reset();
                        benchmark::DoNotOptimize(v);
                        continue;
                    }
                    if (owner_pushed_all.load(std::memory_order_acquire)) {
                        std::lock_guard<std::mutex> lock(mtx);
                        if (dq.empty()) {
                            break;
                        }
                    }
                    steal_backoff.pause();
                }

                finished_thieves.fetch_add(1, std::memory_order_release);
                ++expected_round;
            }
        });
    }

    std::uint64_t round = 0;
    for (auto _ : state) {
        owner_pushed_all.store(false, std::memory_order_relaxed);
        finished_thieves.store(0, std::memory_order_relaxed);
        ++round;
        start_round.store(round, std::memory_order_release);

        for (std::uint64_t i = 0; i < kTasksPerRound; ++i) {
            {
                std::lock_guard<std::mutex> lock(mtx);
                dq.push_back(i);
            }
            if ((i & 7ULL) == 0ULL) {
                std::uint64_t own = 0;
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    if (!dq.empty()) {
                        own = dq.back();
                        dq.pop_back();
                    }
                }
                benchmark::DoNotOptimize(own);
            }
        }
        while (true) {
            std::uint64_t own = 0;
            {
                std::lock_guard<std::mutex> lock(mtx);
                if (dq.empty()) {
                    break;
                }
                own = dq.back();
                dq.pop_back();
            }
            benchmark::DoNotOptimize(own);
        }
        owner_pushed_all.store(true, std::memory_order_release);

        StealBackoff join_backoff;
        while (finished_thieves.load(std::memory_order_acquire) < num_thieves) {
            join_backoff.pause();
        }
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : thieves) {
        th.join();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(kTasksPerRound));
}

BENCHMARK(BM_WSD_OwnerUncontestedPushPopLatency);
BENCHMARK(BM_WSD_OwnerLastItemPushPopLatency);
BENCHMARK(BM_WSD_BoxedPoolOwnerPushPopLatency);
BENCHMARK(BM_MutexDeque_OwnerPushPopLatency);
BENCHMARK(BM_WSD_OwnerLifoBurst)->Arg(64)->Arg(1024)->Arg(8192);
BENCHMARK(BM_WSD_OneOwnerMultiThiefThroughput)->Arg(1)->Arg(3)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MutexDeque_OneOwnerMultiThiefThroughput)
    ->Arg(1)
    ->Arg(3)
    ->Unit(benchmark::kMillisecond);

} // namespace

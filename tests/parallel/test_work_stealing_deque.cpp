#include "algoat/parallel/work_stealing_deque.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using algoat::parallel::StealBackoff;
using algoat::parallel::WorkStealingDeque;

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ALGOAT_TEST_HAS_ASAN 1
#endif
#if __has_feature(thread_sanitizer)
#define ALGOAT_TEST_HAS_TSAN 1
#endif
#endif

#if defined(__SANITIZE_ADDRESS__) && !defined(ALGOAT_TEST_HAS_ASAN)
#define ALGOAT_TEST_HAS_ASAN 1
#endif

#if defined(__SANITIZE_THREAD__) && !defined(ALGOAT_TEST_HAS_TSAN)
#define ALGOAT_TEST_HAS_TSAN 1
#endif

struct NonDefaultConstructible {
    int value;
    explicit NonDefaultConstructible(int v) noexcept : value(v) {}
};

struct alignas(128) OverAlignedTask {
    std::uint64_t a{0};
    std::uint64_t b{0};
};

struct LifetimeTracked {
    inline static std::atomic<int> live_count{0};
    std::uint64_t value{0};

    LifetimeTracked() noexcept {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    explicit LifetimeTracked(std::uint64_t v) noexcept : value(v) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked(const LifetimeTracked& other) noexcept : value(other.value) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked(LifetimeTracked&& other) noexcept : value(other.value) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked& operator=(const LifetimeTracked&) noexcept = default;
    LifetimeTracked& operator=(LifetimeTracked&&) noexcept = default;

    ~LifetimeTracked() noexcept {
        live_count.fetch_sub(1, std::memory_order_relaxed);
    }
};

struct ThrowingTask {
    inline static int throws_countdown = -1;
    inline static int live_count = 0;
    int value{0};

    explicit ThrowingTask(int v) : value(v) {
        if (throws_countdown == 0) {
            throw std::runtime_error("simulated task construction failure");
        }
        if (throws_countdown > 0) {
            --throws_countdown;
        }
        ++live_count;
    }

    ThrowingTask(const ThrowingTask& other) : value(other.value) {
        if (throws_countdown == 0) {
            throw std::runtime_error("simulated task copy failure");
        }
        if (throws_countdown > 0) {
            --throws_countdown;
        }
        ++live_count;
    }

    ThrowingTask(ThrowingTask&& other) : value(other.value) {
        if (throws_countdown == 0) {
            throw std::runtime_error("simulated task move failure");
        }
        if (throws_countdown > 0) {
            --throws_countdown;
        }
        ++live_count;
    }

    ThrowingTask& operator=(const ThrowingTask&) = default;
    ThrowingTask& operator=(ThrowingTask&&) = default;

    ~ThrowingTask() noexcept {
        --live_count;
    }
};

// ============================================================================
// Deterministic Single-Thread Unit Tests
// ============================================================================

TEST(WorkStealingDequeTest, InvalidInitialCapacityThrows) {
    EXPECT_THROW((WorkStealingDeque<int>(0)), std::invalid_argument);
    EXPECT_THROW((WorkStealingDeque<int>(3)), std::invalid_argument);
    EXPECT_THROW((WorkStealingDeque<int>(6)), std::invalid_argument);
    EXPECT_THROW((WorkStealingDeque<int>(100)), std::invalid_argument);
    EXPECT_THROW((WorkStealingDeque<int>(std::size_t{1} << 63U)), std::invalid_argument);

    WorkStealingDeque<int> default_dq;
    EXPECT_EQ(default_dq.capacity(), 64U);
    EXPECT_TRUE(default_dq.empty());
    EXPECT_EQ(default_dq.size(), 0U);
}

TEST(WorkStealingDequeTest, StealBackoffStepsPastMaxSpinsAndResets) {
    StealBackoff backoff;
    // Step past kMaxPauseSpins (1, 2, 4, 8, 16, 32, 64 -> yield branch)
    for (int i = 0; i < 10; ++i) {
        backoff.pause();
    }
    backoff.reset();
    backoff.pause();
    algoat::parallel::cpu_relax();
    SUCCEED();
}

TEST(WorkStealingDequeTest, LifoPopBottomAndFifoStealTop) {
    WorkStealingDeque<int> dq(8);
    EXPECT_EQ(dq.pop_bottom(), std::nullopt);
    EXPECT_EQ(dq.steal_top(), std::nullopt);

    for (int i = 1; i <= 6; ++i) {
        dq.push_bottom(i * 10);
    }
    EXPECT_EQ(dq.size(), 6U);
    EXPECT_FALSE(dq.empty());

    // Owner pops from bottom in LIFO order: 60, 50
    EXPECT_EQ(dq.pop_bottom(), 60);
    EXPECT_EQ(dq.pop_bottom(), 50);

    // Thief steals from top in FIFO order: 10, 20
    EXPECT_EQ(dq.steal_top(), 10);
    EXPECT_EQ(dq.steal_top(), 20);

    // Remaining items [30, 40]: LIFO pop gets 40, last-item pop gets 30
    EXPECT_EQ(dq.pop_bottom(), 40);
    EXPECT_EQ(dq.pop_bottom(), 30);
    EXPECT_TRUE(dq.empty());
    EXPECT_EQ(dq.pop_bottom(), std::nullopt);
    EXPECT_EQ(dq.steal_top(), std::nullopt);
}

TEST(WorkStealingDequeTest, DynamicCircularResizePreservesOrderAcrossWrappedOffsets) {
    WorkStealingDeque<std::uint64_t> dq(1);
    EXPECT_EQ(dq.capacity(), 1U);

    // Advance top_ and bottom_ to non-zero wrapped offset before triggering multiple resizes
    dq.push_bottom(999ULL);
    EXPECT_EQ(dq.steal_top(), 999ULL);
    dq.push_bottom(1000ULL);
    dq.push_bottom(1001ULL);
    EXPECT_GE(dq.capacity(), 2U);
    EXPECT_EQ(dq.steal_top(), 1000ULL);

    // Push 2047 more items -> total 2048 live items [1001 .. 3048]
    for (std::uint64_t v = 1002; v <= 3048; ++v) {
        dq.push_bottom(v);
    }
    EXPECT_EQ(dq.size(), 2048U);
    EXPECT_EQ(dq.capacity(), 2048U);

    for (std::uint64_t expected = 1001; expected <= 2000; ++expected) {
        EXPECT_EQ(dq.steal_top(), expected);
    }
    for (std::uint64_t expected = 3048; expected >= 2001; --expected) {
        EXPECT_EQ(dq.pop_bottom(), expected);
    }
    EXPECT_TRUE(dq.empty());
}

TEST(WorkStealingDequeTest, MoveOnlyNonDefaultOverAlignedAndLifetimeCleanup) {
    // 1. Move-only std::unique_ptr<int> (Tier 2 boxed pool)
    {
        WorkStealingDeque<std::unique_ptr<int>> dq(2);
        dq.push_bottom(std::make_unique<int>(10));
        dq.emplace_bottom(new int(20));
        dq.push_bottom(std::make_unique<int>(30)); // triggers resize on Tier 2
        EXPECT_EQ(dq.capacity(), 4U);

        auto stolen = dq.steal_top();
        ASSERT_TRUE(stolen.has_value());
        EXPECT_EQ(**stolen, 10);

        auto popped1 = dq.pop_bottom();
        ASSERT_TRUE(popped1.has_value());
        EXPECT_EQ(**popped1, 30);

        auto popped2 = dq.pop_bottom();
        ASSERT_TRUE(popped2.has_value());
        EXPECT_EQ(**popped2, 20);
        EXPECT_TRUE(dq.empty());
    }

    // 2. Non-default-constructible type
    {
        WorkStealingDeque<NonDefaultConstructible> dq(4);
        dq.emplace_bottom(77);
        dq.emplace_bottom(88);
        auto t = dq.steal_top();
        ASSERT_TRUE(t.has_value());
        EXPECT_EQ(t->value, 77);
        auto b = dq.pop_bottom();
        ASSERT_TRUE(b.has_value());
        EXPECT_EQ(b->value, 88);
    }

    // 3. Over-aligned 128-byte task type
    {
        WorkStealingDeque<OverAlignedTask> dq(2);
        dq.push_bottom(OverAlignedTask{1ULL, 2ULL});
        dq.push_bottom(OverAlignedTask{3ULL, 4ULL});
        dq.push_bottom(OverAlignedTask{5ULL, 6ULL});

        auto s = dq.steal_top();
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->a, 1ULL);
        EXPECT_EQ(s->b, 2ULL);
    }

    // 4. Non-empty destructor drains and destroys all remaining live tasks
    LifetimeTracked::live_count.store(0, std::memory_order_relaxed);
    {
        WorkStealingDeque<LifetimeTracked> dq(4);
        for (std::uint64_t i = 0; i < 10; ++i) {
            dq.emplace_bottom(i);
        }
        EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 10);
        (void)dq.pop_bottom();
        (void)dq.steal_top();
        EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 8);
    }
    EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 0);
}

TEST(WorkStealingDequeTest, ExceptionSafetyOnConstructAndExtract) {
    ThrowingTask::live_count = 0;
    {
        WorkStealingDeque<ThrowingTask> dq(4);
        ThrowingTask::throws_countdown = -1;
        dq.emplace_bottom(1);
        dq.emplace_bottom(2);
        EXPECT_EQ(dq.size(), 2U);

        // Throwing construction inside emplace_bottom leaves deque intact
        ThrowingTask::throws_countdown = 0;
        EXPECT_THROW(dq.emplace_bottom(3), std::runtime_error);
        EXPECT_EQ(dq.size(), 2U);

        // Throwing move during pop_bottom recycles node cleanly without leaking
        ThrowingTask::throws_countdown = 0;
        EXPECT_THROW((void)dq.pop_bottom(), std::runtime_error);
        EXPECT_EQ(dq.size(), 1U);

        // Throwing move during steal_top recycles node to return list without leaking
        ThrowingTask::throws_countdown = 0;
        EXPECT_THROW((void)dq.steal_top(), std::runtime_error);
        EXPECT_TRUE(dq.empty());

        // Returned node is still healthy and reusable on subsequent pushes
        ThrowingTask::throws_countdown = -1;
        dq.emplace_bottom(42);
        auto res = dq.pop_bottom();
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->value, 42);

        // Throwing move during last-item pop_bottom (t == b CAS branch)
        dq.emplace_bottom(99);
        EXPECT_EQ(dq.size(), 1U);
        ThrowingTask::throws_countdown = 0;
        EXPECT_THROW((void)dq.pop_bottom(), std::runtime_error);
        EXPECT_TRUE(dq.empty());

        // Throwing construction right after grow_array leaves existing items intact
        WorkStealingDeque<ThrowingTask> small_dq(2);
        ThrowingTask::throws_countdown = -1;
        small_dq.emplace_bottom(10);
        small_dq.emplace_bottom(20);
        EXPECT_EQ(small_dq.capacity(), 2U);

        ThrowingTask::throws_countdown = 0;
        EXPECT_THROW(small_dq.emplace_bottom(30), std::runtime_error);
        EXPECT_EQ(small_dq.capacity(), 4U);
        EXPECT_EQ(small_dq.size(), 2U);

        ThrowingTask::throws_countdown = -1;
        auto second = small_dq.pop_bottom();
        ASSERT_TRUE(second.has_value());
        EXPECT_EQ(second->value, 20);
        auto first = small_dq.pop_bottom();
        ASSERT_TRUE(first.has_value());
        EXPECT_EQ(first->value, 10);
        EXPECT_TRUE(small_dq.empty());
    }
    EXPECT_EQ(ThrowingTask::live_count, 0);
}

// ============================================================================
// Multi-Threaded Concurrency & Stress Suite
// ============================================================================

TEST(WorkStealingDequeTest, LastItemRaceArbitrationZeroLossOrDuplication) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::size_t kItems = 50'000U;
#else
    constexpr std::size_t kItems = 300'000U;
#endif
    constexpr std::size_t kThieves = 7U;

    WorkStealingDeque<std::size_t> dq(16);
    std::vector<std::atomic<std::uint8_t>> seen(kItems);
    for (auto& flag : seen) {
        flag.store(0U, std::memory_order_relaxed);
    }

    std::atomic<bool> owner_done{false};
    std::atomic<std::size_t> claimed_count{0};

    std::vector<std::thread> thieves;
    thieves.reserve(kThieves);
    for (std::size_t t = 0; t < kThieves; ++t) {
        thieves.emplace_back([&]() {
            StealBackoff backoff;
            std::size_t local_claimed = 0;
            while (true) {
                if (!dq.empty()) {
                    if (auto item = dq.steal_top()) {
                        backoff.reset();
                        const std::uint8_t prev =
                            seen[*item].fetch_add(1U, std::memory_order_relaxed);
                        ASSERT_EQ(prev, 0U);
                        ++local_claimed;
                        continue;
                    }
                }
                if (owner_done.load(std::memory_order_acquire) && dq.empty()) {
                    if (auto item = dq.steal_top()) {
                        const std::uint8_t prev =
                            seen[*item].fetch_add(1U, std::memory_order_relaxed);
                        ASSERT_EQ(prev, 0U);
                        ++local_claimed;
                        continue;
                    }
                    break;
                }
                backoff.pause();
            }
            claimed_count.fetch_add(local_claimed, std::memory_order_relaxed);
        });
    }

    // Owner pushes 1 item and immediately races with 7 thieves on t == b!
    std::size_t owner_claimed = 0;
    for (std::size_t i = 0; i < kItems; ++i) {
        dq.push_bottom(i);
        if (auto item = dq.pop_bottom()) {
            const std::uint8_t prev = seen[*item].fetch_add(1U, std::memory_order_relaxed);
            ASSERT_EQ(prev, 0U);
            ++owner_claimed;
        }
    }
    owner_done.store(true, std::memory_order_release);

    for (auto& th : thieves) {
        th.join();
    }

    EXPECT_TRUE(dq.empty());
    EXPECT_EQ(owner_claimed + claimed_count.load(std::memory_order_relaxed), kItems);
    for (std::size_t i = 0; i < kItems; ++i) {
        EXPECT_EQ(seen[i].load(std::memory_order_relaxed), 1U);
    }
}

TEST(WorkStealingDequeTest, OneWorkerFifteenThievesTenMillionTasksStress) {
    // Acceptance Criterion #2: 1 worker producing 10^7 tasks with 15 concurrent thieves
    // stealing simultaneously with zero lost or duplicated tasks (and exercising dynamic
    // circular resizing starting from initial_capacity = 64).
    constexpr std::size_t kThieves = 15U;
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kTotalTasks = 300'000ULL;
#else
    constexpr std::uint64_t kTotalTasks = 10'000'000ULL;
#endif

    WorkStealingDeque<std::uint64_t> dq(64);
    std::atomic<bool> producer_done{false};
    std::atomic<std::uint64_t> total_claimed{0};
    std::atomic<std::uint64_t> total_xor{0};
    std::atomic<std::uint64_t> total_sum{0};

    // Bitset of 64-bit atomic words to guarantee strictly zero duplicate claims across all 10^7 IDs
    const std::size_t num_words = static_cast<std::size_t>((kTotalTasks + 63ULL) / 64ULL);
    auto claimed_bits = std::make_unique<std::atomic<std::uint64_t>[]>(num_words);
    for (std::size_t i = 0; i < num_words; ++i) {
        claimed_bits[i].store(0ULL, std::memory_order_relaxed);
    }

    auto mark_task = [&](std::uint64_t id) {
        ASSERT_LT(id, kTotalTasks);
        const auto word_idx = static_cast<std::size_t>(id >> 6U);
        const std::uint64_t bit = std::uint64_t{1} << (id & 63U);
        const std::uint64_t prev =
            claimed_bits[word_idx].fetch_or(bit, std::memory_order_relaxed);
        ASSERT_EQ(prev & bit, 0ULL);
    };

    std::vector<std::thread> thieves;
    thieves.reserve(kThieves);
    for (std::size_t t = 0; t < kThieves; ++t) {
        thieves.emplace_back([&]() {
            StealBackoff backoff;
            std::uint64_t local_count = 0;
            std::uint64_t local_xor = 0;
            std::uint64_t local_sum = 0;

            while (true) {
                if (!dq.empty()) {
                    if (auto id = dq.steal_top()) {
                        backoff.reset();
                        mark_task(*id);
                        ++local_count;
                        local_xor ^= *id;
                        local_sum += *id;
                        continue;
                    }
                }
                if (producer_done.load(std::memory_order_acquire)) {
                    while (auto id = dq.steal_top()) {
                        mark_task(*id);
                        ++local_count;
                        local_xor ^= *id;
                        local_sum += *id;
                    }
                    break;
                }
                backoff.pause();
            }

            total_claimed.fetch_add(local_count, std::memory_order_relaxed);
            total_xor.fetch_xor(local_xor, std::memory_order_relaxed);
            total_sum.fetch_add(local_sum, std::memory_order_relaxed);
        });
    }

    // Owner pushes bursts and interleaves local LIFO pops while 15 thieves steal concurrently
    std::uint64_t owner_count = 0;
    std::uint64_t owner_xor = 0;
    std::uint64_t owner_sum = 0;
    std::uint64_t next_id = 0;

    while (next_id < kTotalTasks) {
        const std::uint64_t burst = std::min<std::uint64_t>(32ULL, kTotalTasks - next_id);
        for (std::uint64_t i = 0; i < burst; ++i) {
            dq.push_bottom(next_id++);
        }
        // Owner consumes up to 8 tasks locally in LIFO order, leaving the rest for thieves
        for (int k = 0; k < 8; ++k) {
            if (auto id = dq.pop_bottom()) {
                mark_task(*id);
                ++owner_count;
                owner_xor ^= *id;
                owner_sum += *id;
            } else {
                break;
            }
        }
    }

    while (auto id = dq.pop_bottom()) {
        mark_task(*id);
        ++owner_count;
        owner_xor ^= *id;
        owner_sum += *id;
    }
    producer_done.store(true, std::memory_order_release);

    for (auto& th : thieves) {
        th.join();
    }

    std::uint64_t expected_xor = 0;
    std::uint64_t expected_sum = 0;
    for (std::uint64_t i = 0; i < kTotalTasks; ++i) {
        expected_xor ^= i;
        expected_sum += i;
    }

    EXPECT_TRUE(dq.empty());
    EXPECT_EQ(owner_count + total_claimed.load(std::memory_order_relaxed), kTotalTasks);
    EXPECT_EQ((owner_xor ^ total_xor.load(std::memory_order_relaxed)), expected_xor);
    EXPECT_EQ((owner_sum + total_sum.load(std::memory_order_relaxed)), expected_sum);
}

TEST(WorkStealingDequeTest, BoxedNodePoolConcurrentRecycleStress) {
    // Stresses Tier-2 slab recycling (owner free list + Treiber thief return stack)
    LifetimeTracked::live_count.store(0, std::memory_order_relaxed);
    {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
        constexpr std::uint64_t kCount = 50'000ULL;
#else
        constexpr std::uint64_t kCount = 250'000ULL;
#endif
        constexpr std::size_t kThieves = 4U;

        WorkStealingDeque<LifetimeTracked> dq(8);
        std::atomic<bool> done{false};
        std::atomic<std::uint64_t> sum{0};
        std::atomic<std::uint64_t> count{0};

        std::vector<std::thread> thieves;
        thieves.reserve(kThieves);
        for (std::size_t t = 0; t < kThieves; ++t) {
            thieves.emplace_back([&]() {
                StealBackoff backoff;
                std::uint64_t l_sum = 0;
                std::uint64_t l_cnt = 0;
                while (true) {
                    if (!dq.empty()) {
                        if (auto item = dq.steal_top()) {
                            backoff.reset();
                            l_sum += item->value;
                            ++l_cnt;
                            continue;
                        }
                    }
                    if (done.load(std::memory_order_acquire)) {
                        while (auto item = dq.steal_top()) {
                            l_sum += item->value;
                            ++l_cnt;
                        }
                        break;
                    }
                    backoff.pause();
                }
                sum.fetch_add(l_sum, std::memory_order_relaxed);
                count.fetch_add(l_cnt, std::memory_order_relaxed);
            });
        }

        std::uint64_t o_sum = 0;
        std::uint64_t o_cnt = 0;
        for (std::uint64_t i = 1; i <= kCount; ++i) {
            dq.emplace_bottom(i);
            if ((i & 3ULL) == 0ULL) {
                if (auto item = dq.pop_bottom()) {
                    o_sum += item->value;
                    ++o_cnt;
                }
            }
        }
        while (auto item = dq.pop_bottom()) {
            o_sum += item->value;
            ++o_cnt;
        }
        done.store(true, std::memory_order_release);

        for (auto& th : thieves) {
            th.join();
        }

        const std::uint64_t expected_sum = (kCount * (kCount + 1ULL)) / 2ULL;
        EXPECT_EQ(o_cnt + count.load(std::memory_order_relaxed), kCount);
        EXPECT_EQ(o_sum + sum.load(std::memory_order_relaxed), expected_sum);
    }
    EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 0);
}

TEST(WorkStealingDequeTest, MultiWorkerDivideAndConquerSchedulerSimulation) {
    // Simulates a 4-worker Cilk/TBB work-stealing pool splitting [0, N) intervals recursively
    struct RangeTask {
        std::uint64_t lo;
        std::uint64_t hi;
    };

    constexpr std::size_t kWorkers = 4U;
    constexpr std::uint64_t kRangeEnd = 100'000ULL;
    constexpr std::uint64_t kLeafThreshold = 64ULL;

    std::vector<std::unique_ptr<WorkStealingDeque<RangeTask>>> deques;
    deques.reserve(kWorkers);
    for (std::size_t i = 0; i < kWorkers; ++i) {
        deques.push_back(std::make_unique<WorkStealingDeque<RangeTask>>(32));
    }

    std::atomic<std::int64_t> in_flight_tasks{1};
    std::atomic<std::uint64_t> global_sum{0};
    deques[0]->push_bottom(RangeTask{1ULL, kRangeEnd + 1ULL});

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (std::size_t w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w]() {
            StealBackoff backoff;
            std::uint64_t local_sum = 0;

            auto execute = [&](RangeTask task) {
                while (task.hi - task.lo > kLeafThreshold) {
                    const std::uint64_t mid = task.lo + ((task.hi - task.lo) / 2ULL);
                    in_flight_tasks.fetch_add(1, std::memory_order_relaxed);
                    deques[w]->push_bottom(RangeTask{mid, task.hi});
                    task.hi = mid;
                }
                for (std::uint64_t x = task.lo; x < task.hi; ++x) {
                    local_sum += x;
                }
                in_flight_tasks.fetch_sub(1, std::memory_order_release);
            };

            while (in_flight_tasks.load(std::memory_order_acquire) > 0) {
                if (auto own = deques[w]->pop_bottom()) {
                    backoff.reset();
                    execute(*own);
                    continue;
                }

                bool stole = false;
                for (std::size_t offset = 1; offset < kWorkers; ++offset) {
                    const std::size_t victim = (w + offset) % kWorkers;
                    if (!deques[victim]->empty()) {
                        if (auto stolen = deques[victim]->steal_top()) {
                            backoff.reset();
                            execute(*stolen);
                            stole = true;
                            break;
                        }
                    }
                }

                if (!stole) {
                    backoff.pause();
                }
            }

            global_sum.fetch_add(local_sum, std::memory_order_relaxed);
        });
    }

    for (auto& th : workers) {
        th.join();
    }

    const std::uint64_t expected = (kRangeEnd * (kRangeEnd + 1ULL)) / 2ULL;
    EXPECT_EQ(global_sum.load(std::memory_order_relaxed), expected);
}

TEST(WorkStealingDequeTest, ConcurrentDynamicResizeUnderActiveStealing) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kCount = 40'000ULL;
#else
    constexpr std::uint64_t kCount = 200'000ULL;
#endif
    constexpr std::uint64_t kBurst = 512ULL;

    // 1. Tier-1 inline atomic: start at initial_capacity = 1, burst 512 items under 6 thieves
    {
        constexpr std::size_t kInitCap = 1U;
        constexpr std::size_t kThieves = 6U;
        WorkStealingDeque<std::uint64_t> dq(kInitCap);
        std::atomic<bool> done{false};
        std::atomic<std::uint64_t> stolen_count{0};
        std::atomic<std::uint64_t> stolen_xor{0};

        std::vector<std::thread> thieves;
        thieves.reserve(kThieves);
        for (std::size_t t = 0; t < kThieves; ++t) {
            thieves.emplace_back([&]() {
                StealBackoff backoff;
                std::uint64_t l_cnt = 0;
                std::uint64_t l_xor = 0;
                while (true) {
                    if (!dq.empty()) {
                        if (auto v = dq.steal_top()) {
                            backoff.reset();
                            ++l_cnt;
                            l_xor ^= *v;
                            continue;
                        }
                    }
                    if (done.load(std::memory_order_acquire)) {
                        while (auto v = dq.steal_top()) {
                            ++l_cnt;
                            l_xor ^= *v;
                        }
                        break;
                    }
                    backoff.pause();
                }
                stolen_count.fetch_add(l_cnt, std::memory_order_relaxed);
                stolen_xor.fetch_xor(l_xor, std::memory_order_relaxed);
            });
        }

        std::uint64_t owner_cnt = 0;
        std::uint64_t owner_xor = 0;
        std::uint64_t next = 0;
        while (next < kCount) {
            const std::uint64_t n = std::min<std::uint64_t>(kBurst, kCount - next);
            for (std::uint64_t i = 0; i < n; ++i) {
                dq.push_bottom(next++);
            }
            for (std::uint64_t i = 0; i < 16ULL; ++i) {
                if (auto v = dq.pop_bottom()) {
                    ++owner_cnt;
                    owner_xor ^= *v;
                } else {
                    break;
                }
            }
        }
        while (auto v = dq.pop_bottom()) {
            ++owner_cnt;
            owner_xor ^= *v;
        }
        done.store(true, std::memory_order_release);

        for (auto& th : thieves) {
            th.join();
        }

        std::uint64_t expected_xor = 0;
        for (std::uint64_t i = 0; i < kCount; ++i) {
            expected_xor ^= i;
        }
        EXPECT_GT(dq.capacity(), kInitCap);
        EXPECT_TRUE(dq.empty());
        EXPECT_EQ(owner_cnt + stolen_count.load(std::memory_order_relaxed), kCount);
        EXPECT_EQ(owner_xor ^ stolen_xor.load(std::memory_order_relaxed), expected_xor);
    }

    // 2. Tier-2 recycled boxed pool: start at initial_capacity = 2, burst 512 items under 4 thieves
    LifetimeTracked::live_count.store(0, std::memory_order_relaxed);
    {
        constexpr std::size_t kInitCap = 2U;
        constexpr std::size_t kThieves = 4U;
        WorkStealingDeque<LifetimeTracked> dq(kInitCap);
        std::atomic<bool> done{false};
        std::atomic<std::uint64_t> stolen_cnt{0};
        std::atomic<std::uint64_t> stolen_sum{0};

        std::vector<std::thread> thieves;
        thieves.reserve(kThieves);
        for (std::size_t t = 0; t < kThieves; ++t) {
            thieves.emplace_back([&]() {
                StealBackoff backoff;
                std::uint64_t l_cnt = 0;
                std::uint64_t l_sum = 0;
                while (true) {
                    if (!dq.empty()) {
                        if (auto v = dq.steal_top()) {
                            backoff.reset();
                            ++l_cnt;
                            l_sum += v->value;
                            continue;
                        }
                    }
                    if (done.load(std::memory_order_acquire)) {
                        while (auto v = dq.steal_top()) {
                            ++l_cnt;
                            l_sum += v->value;
                        }
                        break;
                    }
                    backoff.pause();
                }
                stolen_cnt.fetch_add(l_cnt, std::memory_order_relaxed);
                stolen_sum.fetch_add(l_sum, std::memory_order_relaxed);
            });
        }

        std::uint64_t owner_cnt = 0;
        std::uint64_t owner_sum = 0;
        std::uint64_t next = 1ULL;
        while (next <= kCount) {
            const std::uint64_t n = std::min<std::uint64_t>(kBurst, kCount - next + 1ULL);
            for (std::uint64_t i = 0; i < n; ++i) {
                dq.emplace_bottom(next++);
            }
            for (std::uint64_t i = 0; i < 16ULL; ++i) {
                if (auto v = dq.pop_bottom()) {
                    ++owner_cnt;
                    owner_sum += v->value;
                } else {
                    break;
                }
            }
        }
        while (auto v = dq.pop_bottom()) {
            ++owner_cnt;
            owner_sum += v->value;
        }
        done.store(true, std::memory_order_release);

        for (auto& th : thieves) {
            th.join();
        }

        const std::uint64_t expected_sum = (kCount * (kCount + 1ULL)) / 2ULL;
        EXPECT_GT(dq.capacity(), kInitCap);
        EXPECT_TRUE(dq.empty());
        EXPECT_EQ(owner_cnt + stolen_cnt.load(std::memory_order_relaxed), kCount);
        EXPECT_EQ(owner_sum + stolen_sum.load(std::memory_order_relaxed), expected_sum);
    }
    EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 0);
}

TEST(WorkStealingDequeTest, ConcurrentMoveOnlyUniquePtrStealing) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kCount = 20'000ULL;
#else
    constexpr std::uint64_t kCount = 100'000ULL;
#endif
    constexpr std::size_t kInitCap = 2U;
    constexpr std::size_t kThieves = 4U;

    WorkStealingDeque<std::unique_ptr<std::uint64_t>> dq(kInitCap);
    std::atomic<bool> done{false};
    std::atomic<std::uint64_t> stolen_cnt{0};
    std::atomic<std::uint64_t> stolen_sum{0};

    std::vector<std::thread> thieves;
    thieves.reserve(kThieves);
    for (std::size_t t = 0; t < kThieves; ++t) {
        thieves.emplace_back([&]() {
            StealBackoff backoff;
            std::uint64_t l_cnt = 0;
            std::uint64_t l_sum = 0;
            while (true) {
                if (!dq.empty()) {
                    if (auto ptr = dq.steal_top()) {
                        backoff.reset();
                        ASSERT_NE(*ptr, nullptr);
                        l_sum += **ptr;
                        ++l_cnt;
                        continue;
                    }
                }
                if (done.load(std::memory_order_acquire)) {
                    while (auto ptr = dq.steal_top()) {
                        ASSERT_NE(*ptr, nullptr);
                        l_sum += **ptr;
                        ++l_cnt;
                    }
                    break;
                }
                backoff.pause();
            }
            stolen_cnt.fetch_add(l_cnt, std::memory_order_relaxed);
            stolen_sum.fetch_add(l_sum, std::memory_order_relaxed);
        });
    }

    std::uint64_t owner_cnt = 0;
    std::uint64_t owner_sum = 0;
    for (std::uint64_t i = 1ULL; i <= kCount; ++i) {
        dq.push_bottom(std::make_unique<std::uint64_t>(i));
        if ((i & 15ULL) == 0ULL) {
            if (auto ptr = dq.pop_bottom()) {
                ASSERT_NE(*ptr, nullptr);
                owner_sum += **ptr;
                ++owner_cnt;
            }
        }
    }
    while (auto ptr = dq.pop_bottom()) {
        ASSERT_NE(*ptr, nullptr);
        owner_sum += **ptr;
        ++owner_cnt;
    }
    done.store(true, std::memory_order_release);

    for (auto& th : thieves) {
        th.join();
    }

    const std::uint64_t expected_sum = (kCount * (kCount + 1ULL)) / 2ULL;
    EXPECT_GT(dq.capacity(), kInitCap);
    EXPECT_TRUE(dq.empty());
    EXPECT_EQ(owner_cnt + stolen_cnt.load(std::memory_order_relaxed), kCount);
    EXPECT_EQ(owner_sum + stolen_sum.load(std::memory_order_relaxed), expected_sum);
}

} // namespace

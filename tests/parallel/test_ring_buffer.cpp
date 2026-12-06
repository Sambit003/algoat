#include "algoat/parallel/ring_buffer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using algoat::parallel::MPMCQueue;
using algoat::parallel::SPSCQueue;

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

struct LifetimeTracked {
    inline static std::atomic<int> live_count{0};
    int value{0};

    LifetimeTracked() noexcept {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    explicit LifetimeTracked(int v) noexcept : value(v) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked(const LifetimeTracked& other) noexcept : value(other.value) {
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked(LifetimeTracked&& other) noexcept : value(other.value) {
        other.value = -1;
        live_count.fetch_add(1, std::memory_order_relaxed);
    }

    LifetimeTracked& operator=(const LifetimeTracked& other) noexcept = default;

    LifetimeTracked& operator=(LifetimeTracked&& other) noexcept {
        value = other.value;
        other.value = -1;
        return *this;
    }

    ~LifetimeTracked() noexcept {
        live_count.fetch_sub(1, std::memory_order_relaxed);
    }
};

struct ThrowingCopyItem {
    inline static int copies_until_throw = -1;
    int value{0};

    ThrowingCopyItem() noexcept = default;
    explicit ThrowingCopyItem(int v) noexcept : value(v) {}

    ThrowingCopyItem(const ThrowingCopyItem& other) : value(other.value) {
        if (copies_until_throw == 0) {
            throw std::runtime_error("simulated copy failure");
        }
        if (copies_until_throw > 0) {
            --copies_until_throw;
        }
    }

    ThrowingCopyItem(ThrowingCopyItem&& other) noexcept : value(other.value) {}
    ThrowingCopyItem& operator=(const ThrowingCopyItem&) = default;
    ThrowingCopyItem& operator=(ThrowingCopyItem&&) noexcept = default;
    ~ThrowingCopyItem() noexcept = default;
};

// ============================================================================
// SPSCQueue Unit Tests
// ============================================================================

TEST(SPSCQueueTest, SingleSlotCapacityWorks) {
    SPSCQueue<int, 1> q;
    EXPECT_EQ(q.capacity(), 1U);
    EXPECT_TRUE(q.empty());
    EXPECT_EQ(q.size(), 0U);

    int out = 0;
    EXPECT_FALSE(q.try_pop(out));

    EXPECT_TRUE(q.try_push(42));
    EXPECT_FALSE(q.empty());
    EXPECT_EQ(q.size(), 1U);
    EXPECT_FALSE(q.try_push(99));

    EXPECT_TRUE(q.try_pop(out));
    EXPECT_EQ(out, 42);
    EXPECT_TRUE(q.empty());
    EXPECT_FALSE(q.try_pop(out));
}

TEST(SPSCQueueTest, BasicFifoAndWrapAround) {
    SPSCQueue<std::uint64_t, 8> q;
    EXPECT_EQ(q.capacity(), 8U);

    for (std::uint64_t round = 0; round < 20; ++round) {
        for (std::uint64_t i = 0; i < 8; ++i) {
            EXPECT_TRUE(q.try_push(round * 100 + i));
        }
        EXPECT_FALSE(q.try_push(999999ULL));
        EXPECT_EQ(q.size(), 8U);

        for (std::uint64_t i = 0; i < 8; ++i) {
            std::uint64_t val = 0;
            EXPECT_TRUE(q.try_pop(val));
            EXPECT_EQ(val, round * 100 + i);
        }
        EXPECT_TRUE(q.empty());
    }
}

TEST(SPSCQueueTest, BulkOperationsTrivialAndNonTrivial) {
    // 1. Trivially copyable wrap-around bulk transfer
    {
        SPSCQueue<int, 8> q;
        std::vector<int> seed = {1, 2, 3, 4, 5};
        EXPECT_EQ(q.push_bulk(std::span<const int>{seed}), 5U);

        std::vector<int> drain(3);
        EXPECT_EQ(q.pop_bulk(std::span<int>{drain}), 3U);
        EXPECT_EQ(drain, (std::vector<int>{1, 2, 3}));

        // Wrap around: 2 elements remain, 6 slots free
        std::vector<int> batch = {10, 20, 30, 40, 50, 60, 70, 80};
        EXPECT_EQ(q.push_bulk(std::span<const int>{batch}), 6U);
        EXPECT_EQ(q.size(), 8U);

        std::vector<int> out(10);
        EXPECT_EQ(q.pop_bulk(std::span<int>{out}), 8U);
        out.resize(8);
        EXPECT_EQ(out, (std::vector<int>{4, 5, 10, 20, 30, 40, 50, 60}));
        EXPECT_TRUE(q.empty());
    }

    // 2. Non-trivial std::string wrap-around bulk transfer
    {
        SPSCQueue<std::string, 4> q;
        std::vector<std::string> in1 = {"alpha", "beta", "gamma"};
        EXPECT_EQ(q.push_bulk(std::span<const std::string>{in1}), 3U);

        std::vector<std::string> out1(2);
        EXPECT_EQ(q.pop_bulk(std::span<std::string>{out1}), 2U);
        EXPECT_EQ(out1, (std::vector<std::string>{"alpha", "beta"}));

        std::vector<std::string> in2 = {"delta", "epsilon", "zeta", "eta"};
        EXPECT_EQ(q.push_bulk(std::span<const std::string>{in2}), 3U);

        std::vector<std::string> out2(4);
        EXPECT_EQ(q.pop_bulk(std::span<std::string>{out2}), 4U);
        EXPECT_EQ(out2, (std::vector<std::string>{"gamma", "delta", "epsilon", "zeta"}));
        EXPECT_TRUE(q.empty());
    }
}

TEST(SPSCQueueTest, NonDefaultConstructibleMoveOnlyAndLifetimeCleanup) {
    // Move-only unique_ptr
    {
        SPSCQueue<std::unique_ptr<int>, 4> q;
        EXPECT_TRUE(q.try_push(std::make_unique<int>(77)));
        EXPECT_TRUE(q.try_emplace(new int(88)));

        std::unique_ptr<int> p;
        EXPECT_TRUE(q.try_pop(p));
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(*p, 77);
        EXPECT_TRUE(q.try_pop(p));
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(*p, 88);
    }

    // Non-default constructible
    {
        SPSCQueue<NonDefaultConstructible, 4> q;
        EXPECT_TRUE(q.try_emplace(123));
        NonDefaultConstructible out(0);
        EXPECT_TRUE(q.try_pop(out));
        EXPECT_EQ(out.value, 123);
    }

    // Non-empty destructor destroys all remaining live objects cleanly
    LifetimeTracked::live_count.store(0, std::memory_order_relaxed);
    {
        SPSCQueue<LifetimeTracked, 8> q;
        for (int i = 0; i < 6; ++i) {
            EXPECT_TRUE(q.try_emplace(i));
        }
        EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 6);

        LifetimeTracked popped(-1);
        EXPECT_TRUE(q.try_pop(popped));
        EXPECT_EQ(popped.value, 0);
        EXPECT_TRUE(q.try_pop(popped));
        EXPECT_EQ(popped.value, 1);
        // 4 live in queue + 1 in `popped`
        EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 5);
    }
    EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 0);
}

TEST(SPSCQueueTest, ExceptionSafetyOnThrowingCopy) {
    SPSCQueue<ThrowingCopyItem, 4> q;
    ThrowingCopyItem::copies_until_throw = -1;
    EXPECT_TRUE(q.try_emplace(1));

    // Single push throw leaves queue intact
    ThrowingCopyItem item(2);
    ThrowingCopyItem::copies_until_throw = 0;
    EXPECT_THROW(static_cast<void>(q.try_push(item)), std::runtime_error);
    EXPECT_EQ(q.size(), 1U);

    // Bulk push throw rolls back partial constructions cleanly
    std::vector<ThrowingCopyItem> batch;
    ThrowingCopyItem::copies_until_throw = -1;
    batch.emplace_back(10);
    batch.emplace_back(20);
    batch.emplace_back(30);
    ThrowingCopyItem::copies_until_throw = 1;
    EXPECT_THROW(static_cast<void>(q.push_bulk(std::span<const ThrowingCopyItem>{batch})),
                 std::runtime_error);
    EXPECT_EQ(q.size(), 1U);

    ThrowingCopyItem::copies_until_throw = -1;
    ThrowingCopyItem out;
    EXPECT_TRUE(q.try_pop(out));
    EXPECT_EQ(out.value, 1);
    EXPECT_TRUE(q.empty());
}

// ============================================================================
// MPMCQueue Unit Tests
// ============================================================================

TEST(MPMCQueueTest, InvalidCapacityThrows) {
    EXPECT_THROW((MPMCQueue<int>(0)), std::invalid_argument);
    EXPECT_THROW((MPMCQueue<int>(1)), std::invalid_argument);
    EXPECT_THROW((MPMCQueue<int>(3)), std::invalid_argument);
    EXPECT_THROW((MPMCQueue<int>(6)), std::invalid_argument);
    EXPECT_THROW((MPMCQueue<int>(100)), std::invalid_argument);
}

TEST(MPMCQueueTest, BasicFifoWrapAroundAndLifetimeCleanup) {
    MPMCQueue<std::uint64_t> q(8);
    EXPECT_EQ(q.capacity(), 8U);
    EXPECT_TRUE(q.empty());

    for (std::uint64_t round = 0; round < 16; ++round) {
        for (std::uint64_t i = 0; i < 8; ++i) {
            EXPECT_TRUE(q.try_push(round * 10 + i));
        }
        EXPECT_FALSE(q.try_push(999ULL));
        EXPECT_EQ(q.size(), 8U);

        for (std::uint64_t i = 0; i < 8; ++i) {
            std::uint64_t val = 0;
            EXPECT_TRUE(q.try_pop(val));
            EXPECT_EQ(val, round * 10 + i);
        }
        EXPECT_TRUE(q.empty());
    }

    // Move-only unique_ptr + non-empty destructor cleanup
    LifetimeTracked::live_count.store(0, std::memory_order_relaxed);
    {
        MPMCQueue<LifetimeTracked> lq(8);
        for (int i = 0; i < 5; ++i) {
            EXPECT_TRUE(lq.try_emplace(i));
        }
        EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 5);
        LifetimeTracked popped(-1);
        EXPECT_TRUE(lq.try_pop(popped));
        EXPECT_EQ(popped.value, 0);
    }
    EXPECT_EQ(LifetimeTracked::live_count.load(std::memory_order_relaxed), 0);

    // Throwing copy does not wedge a claimed slot
    {
        MPMCQueue<ThrowingCopyItem> tq(4);
        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(tq.try_emplace(7));

        ThrowingCopyItem bad(9);
        ThrowingCopyItem::copies_until_throw = 0;
        EXPECT_THROW(static_cast<void>(tq.try_push(bad)), std::runtime_error);

        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(tq.try_emplace(8));

        ThrowingCopyItem out;
        EXPECT_TRUE(tq.try_pop(out));
        EXPECT_EQ(out.value, 7);
        EXPECT_TRUE(tq.try_pop(out));
        EXPECT_EQ(out.value, 8);
        EXPECT_TRUE(tq.empty());
    }
}

// ============================================================================
// Multi-Threaded Concurrency & Stress Tests
// ============================================================================

TEST(SPSCQueueTest, ConcurrentProducerConsumerStrictFifo) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kCount = 500'000ULL;
#else
    constexpr std::uint64_t kCount = 5'000'000ULL;
#endif
    SPSCQueue<std::uint64_t, 1024> q;

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < kCount; ++i) {
            while (!q.try_push(i)) {
                std::this_thread::yield();
            }
        }
    });

    std::thread consumer([&]() {
        for (std::uint64_t expected = 0; expected < kCount; ++expected) {
            std::uint64_t val = 0;
            while (!q.try_pop(val)) {
                std::this_thread::yield();
            }
            ASSERT_EQ(val, expected);
        }
    });

    producer.join();
    consumer.join();
    EXPECT_TRUE(q.empty());
}

TEST(SPSCQueueTest, ConcurrentBulkStreamingStrictFifo) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kCount = 500'000ULL;
#else
    constexpr std::uint64_t kCount = 5'000'000ULL;
#endif
    SPSCQueue<std::uint64_t, 2048> q;

    std::thread producer([&]() {
        std::vector<std::uint64_t> buf(64);
        std::uint64_t next = 0;
        while (next < kCount) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(64, kCount - next));
            for (std::size_t i = 0; i < n; ++i) {
                buf[i] = next + i;
            }
            std::size_t pushed = 0;
            while (pushed < n) {
                const std::size_t p = q.push_bulk(std::span<const std::uint64_t>{buf.data() + pushed, n - pushed});
                pushed += p;
                if (p == 0) {
                    std::this_thread::yield();
                }
            }
            next += n;
        }
    });

    std::thread consumer([&]() {
        std::vector<std::uint64_t> buf(53);
        std::uint64_t expected = 0;
        while (expected < kCount) {
            const std::size_t popped = q.pop_bulk(std::span<std::uint64_t>{buf});
            if (popped == 0) {
                std::this_thread::yield();
                continue;
            }
            for (std::size_t i = 0; i < popped; ++i) {
                ASSERT_EQ(buf[i], expected++);
            }
        }
    });

    producer.join();
    consumer.join();
    EXPECT_TRUE(q.empty());
}

TEST(MPMCQueueTest, SixteenThreadStressConservationAndPerProducerOrder) {
    // 8 producers + 8 consumers = 16 concurrent threads.
    // Scales message count under Debug / ASan / TSan to stay fast in CI while
    // running the full 10^8 messages in Release builds when ALGOAT_STRESS_100M=1.
    constexpr std::size_t kProducers = 8;
    constexpr std::size_t kConsumers = 8;
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kPerProducer = 50'000ULL; // 400k messages across 16 threads
#else
    std::uint64_t per_producer = 1'250'000ULL; // 10^7 default in Release
    if (const char* env = std::getenv("ALGOAT_STRESS_100M"); env != nullptr && env[0] == '1') {
        per_producer = 12'500'000ULL; // 10^8 total messages across 16 threads
    }
    const std::uint64_t kPerProducer = per_producer;
#endif
    const std::uint64_t kTotalMessages = kProducers * kPerProducer;

    MPMCQueue<std::uint64_t> q(16384);

    // Pack (producer_id << 48) | seq so we verify exact count, XOR, and sum without huge bitsets.
    std::atomic<std::size_t> active_producers{kProducers};
    std::atomic<std::uint64_t> consumed_total{0};
    std::atomic<std::uint64_t> consumed_xor{0};
    std::atomic<std::uint64_t> consumed_sum{0};
    std::atomic<bool> start_flag{false};

    std::vector<std::thread> producers;
    std::vector<std::thread> consumers;
    producers.reserve(kProducers);
    consumers.reserve(kConsumers);

    std::uint64_t expected_xor = 0;
    std::uint64_t expected_sum = 0;
    for (std::uint64_t p = 0; p < kProducers; ++p) {
        const std::uint64_t tag = p << 48U;
        for (std::uint64_t s = 0; s < kPerProducer; ++s) {
            const std::uint64_t msg = tag | s;
            expected_xor ^= msg;
            expected_sum += msg;
        }
    }

    for (std::size_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            while (!start_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const std::uint64_t tag = static_cast<std::uint64_t>(p) << 48U;
            for (std::uint64_t s = 0; s < kPerProducer; ++s) {
                const std::uint64_t msg = tag | s;
                while (!q.try_push(msg)) {
                    std::this_thread::yield();
                }
            }
            active_producers.fetch_sub(1, std::memory_order_release);
        });
    }

    for (std::size_t c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&]() {
            while (!start_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::uint64_t local_count = 0;
            std::uint64_t local_xor = 0;
            std::uint64_t local_sum = 0;
            std::uint64_t val = 0;

            while (true) {
                if (q.try_pop(val)) {
                    ++local_count;
                    local_xor ^= val;
                    local_sum += val;
                } else if (active_producers.load(std::memory_order_acquire) == 0) {
                    // All producers finished; drain any remaining items before exiting.
                    while (q.try_pop(val)) {
                        ++local_count;
                        local_xor ^= val;
                        local_sum += val;
                    }
                    break;
                } else {
                    std::this_thread::yield();
                }
            }
            consumed_total.fetch_add(local_count, std::memory_order_relaxed);
            consumed_xor.fetch_xor(local_xor, std::memory_order_relaxed);
            consumed_sum.fetch_add(local_sum, std::memory_order_relaxed);
        });
    }

    start_flag.store(true, std::memory_order_release);

    for (auto& t : producers) {
        t.join();
    }
    for (auto& t : consumers) {
        t.join();
    }

    EXPECT_TRUE(q.empty());
    EXPECT_EQ(consumed_total.load(std::memory_order_relaxed), kTotalMessages);
    EXPECT_EQ(consumed_xor.load(std::memory_order_relaxed), expected_xor);
    EXPECT_EQ(consumed_sum.load(std::memory_order_relaxed), expected_sum);
}

} // namespace

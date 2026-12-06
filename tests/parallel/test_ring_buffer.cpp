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

struct alignas(128) OverAlignedItem {
    std::uint64_t a{0};
    std::uint64_t b{0};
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
    inline static int copy_count = 0;
    inline static int live_count = 0;
    int value{0};

    ThrowingCopyItem() noexcept {
        ++live_count;
    }

    explicit ThrowingCopyItem(int v) noexcept : value(v) {
        ++live_count;
    }

    ThrowingCopyItem(const ThrowingCopyItem& other) : value(other.value) {
        ++copy_count;
        if (copies_until_throw == 0) {
            throw std::runtime_error("simulated copy failure");
        }
        if (copies_until_throw > 0) {
            --copies_until_throw;
        }
        ++live_count;
    }

    ThrowingCopyItem(ThrowingCopyItem&& other) noexcept : value(other.value) {
        ++live_count;
    }

    ThrowingCopyItem& operator=(const ThrowingCopyItem&) = default;
    ThrowingCopyItem& operator=(ThrowingCopyItem&&) noexcept = default;

    ~ThrowingCopyItem() noexcept {
        --live_count;
    }
};

struct ThrowingMoveAssignItem {
    inline static int move_assigns_until_throw = -1;
    inline static int live_count = 0;
    int value{0};

    ThrowingMoveAssignItem() noexcept {
        ++live_count;
    }

    explicit ThrowingMoveAssignItem(int v) noexcept : value(v) {
        ++live_count;
    }

    ThrowingMoveAssignItem(const ThrowingMoveAssignItem& other) noexcept : value(other.value) {
        ++live_count;
    }

    ThrowingMoveAssignItem(ThrowingMoveAssignItem&& other) noexcept : value(other.value) {
        ++live_count;
    }

    ThrowingMoveAssignItem& operator=(const ThrowingMoveAssignItem&) noexcept = default;

    ThrowingMoveAssignItem& operator=(ThrowingMoveAssignItem&& other) {
        if (move_assigns_until_throw == 0) {
            throw std::runtime_error("simulated move-assign failure");
        }
        if (move_assigns_until_throw > 0) {
            --move_assigns_until_throw;
        }
        value = other.value;
        return *this;
    }

    ~ThrowingMoveAssignItem() noexcept {
        --live_count;
    }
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

TEST(SPSCQueueTest, BulkOperationsBoundariesTrivialAndNonTrivial) {
    // 1. Empty span and full/empty queue boundary returns
    {
        SPSCQueue<int, 4> q;
        std::vector<int> empty_in;
        std::vector<int> empty_out;
        EXPECT_EQ(q.push_bulk(std::span<const int>{empty_in}), 0U);
        EXPECT_EQ(q.pop_bulk(std::span<int>{empty_out}), 0U);

        std::vector<int> out(4, 0);
        EXPECT_EQ(q.pop_bulk(std::span<int>{out}), 0U);

        std::vector<int> full_batch = {1, 2, 3, 4};
        EXPECT_EQ(q.push_bulk(std::span<const int>{full_batch}), 4U);
        EXPECT_EQ(q.push_bulk(std::span<const int>{full_batch}), 0U);
    }

    // 2. Trivially copyable wrap-around bulk transfer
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

    // 3. Non-trivial std::string wrap-around bulk transfer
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

TEST(SPSCQueueTest, ExceptionSafetyOnThrowingCopyAndWrapAroundRollback) {
    ThrowingCopyItem::live_count = 0;
    {
        SPSCQueue<ThrowingCopyItem, 4> q;
        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(q.try_emplace(1));

        // Single push throw leaves queue intact
        ThrowingCopyItem item(2);
        ThrowingCopyItem::copies_until_throw = 0;
        EXPECT_THROW(static_cast<void>(q.try_push(item)), std::runtime_error);
        EXPECT_EQ(q.size(), 1U);

        // Advance head to index 3 (tail = 2) so a 3-item bulk push wraps across index 0
        // (first_chunk = 1 at index 3, second_chunk = 2 at indices 0 and 1).
        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(q.try_emplace(2));
        EXPECT_TRUE(q.try_emplace(3));
        ThrowingCopyItem popped;
        EXPECT_TRUE(q.try_pop(popped));
        EXPECT_TRUE(q.try_pop(popped));
        EXPECT_EQ(q.size(), 1U);

        std::vector<ThrowingCopyItem> batch;
        batch.emplace_back(10);
        batch.emplace_back(20);
        batch.emplace_back(30);
        // Allow index 3 (first_chunk) and index 0 (first element of second_chunk), throw on index 1
        ThrowingCopyItem::copies_until_throw = 2;
        EXPECT_THROW(static_cast<void>(q.push_bulk(std::span<const ThrowingCopyItem>{batch})),
                     std::runtime_error);
        EXPECT_EQ(q.size(), 1U);

        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(q.try_pop(popped));
        EXPECT_EQ(popped.value, 3);
        EXPECT_TRUE(q.empty());
    }
    EXPECT_EQ(ThrowingCopyItem::live_count, 0);
}

TEST(SPSCQueueTest, ExceptionSafetyOnThrowingMoveAssignInPopAndPopBulk) {
    ThrowingMoveAssignItem::live_count = 0;
    {
        // 1. try_pop PopGuard destroys popped slot and advances tail on throw
        SPSCQueue<ThrowingMoveAssignItem, 4> q;
        ThrowingMoveAssignItem::move_assigns_until_throw = -1;
        EXPECT_TRUE(q.try_emplace(100));
        EXPECT_TRUE(q.try_emplace(200));

        ThrowingMoveAssignItem dst(-1);
        ThrowingMoveAssignItem::move_assigns_until_throw = 0;
        EXPECT_THROW(static_cast<void>(q.try_pop(dst)), std::runtime_error);
        EXPECT_EQ(q.size(), 1U);

        ThrowingMoveAssignItem::move_assigns_until_throw = -1;
        EXPECT_TRUE(q.try_pop(dst));
        EXPECT_EQ(dst.value, 200);
        EXPECT_TRUE(q.empty());

        // 2. pop_bulk catch(...) advances tail past destroyed elements when throwing mid-wrap
        EXPECT_TRUE(q.try_emplace(1));
        EXPECT_TRUE(q.try_emplace(2));
        EXPECT_TRUE(q.try_emplace(3));
        EXPECT_TRUE(q.try_emplace(4));

        std::vector<ThrowingMoveAssignItem> out(4);
        ThrowingMoveAssignItem::move_assigns_until_throw = 2;
        EXPECT_THROW(static_cast<void>(q.pop_bulk(std::span<ThrowingMoveAssignItem>{out})),
                     std::runtime_error);
        EXPECT_EQ(q.size(), 1U);

        ThrowingMoveAssignItem::move_assigns_until_throw = -1;
        EXPECT_TRUE(q.try_pop(dst));
        EXPECT_EQ(dst.value, 4);
        EXPECT_TRUE(q.empty());
    }
    EXPECT_EQ(ThrowingMoveAssignItem::live_count, 0);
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

TEST(MPMCQueueTest, BasicFifoWrapAroundTypesAndAlignment) {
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

    // Move-only unique_ptr
    {
        MPMCQueue<std::unique_ptr<int>> uq(4);
        EXPECT_TRUE(uq.try_push(std::make_unique<int>(11)));
        EXPECT_TRUE(uq.try_emplace(new int(22)));

        std::unique_ptr<int> out;
        EXPECT_TRUE(uq.try_pop(out));
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(*out, 11);
        EXPECT_TRUE(uq.try_pop(out));
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(*out, 22);
        EXPECT_TRUE(uq.empty());
    }

    // Non-default constructible
    {
        MPMCQueue<NonDefaultConstructible> ndq(4);
        EXPECT_TRUE(ndq.try_emplace(456));
        NonDefaultConstructible out(0);
        EXPECT_TRUE(ndq.try_pop(out));
        EXPECT_EQ(out.value, 456);
    }

    // Over-aligned type (alignof(T) == 128 > 64)
    {
        MPMCQueue<OverAlignedItem> oq(4);
        EXPECT_TRUE(oq.try_push(OverAlignedItem{111ULL, 222ULL}));
        OverAlignedItem out{};
        EXPECT_TRUE(oq.try_pop(out));
        EXPECT_EQ(out.a, 111ULL);
        EXPECT_EQ(out.b, 222ULL);
    }

    // Non-empty destructor cleanup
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
}

TEST(MPMCQueueTest, ExceptionSafetyFullPreCheckAndPopGuard) {
    // 1. Throwing copy does not wedge a claimed slot, and full queue skips staging copy
    ThrowingCopyItem::live_count = 0;
    {
        MPMCQueue<ThrowingCopyItem> tq(2);
        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(tq.try_emplace(7));

        ThrowingCopyItem bad(9);
        ThrowingCopyItem::copies_until_throw = 0;
        EXPECT_THROW(static_cast<void>(tq.try_push(bad)), std::runtime_error);

        ThrowingCopyItem::copies_until_throw = -1;
        EXPECT_TRUE(tq.try_emplace(8));
        EXPECT_EQ(tq.size(), 2U);

        // Queue is now full: fast pre-check avoids invoking copy constructor altogether
        const int copies_before = ThrowingCopyItem::copy_count;
        ThrowingCopyItem::copies_until_throw = 0;
        EXPECT_FALSE(tq.try_push(bad));
        EXPECT_EQ(ThrowingCopyItem::copy_count, copies_before);

        ThrowingCopyItem::copies_until_throw = -1;
        ThrowingCopyItem out;
        EXPECT_TRUE(tq.try_pop(out));
        EXPECT_EQ(out.value, 7);
        EXPECT_TRUE(tq.try_pop(out));
        EXPECT_EQ(out.value, 8);
        EXPECT_TRUE(tq.empty());
    }
    EXPECT_EQ(ThrowingCopyItem::live_count, 0);

    // 2. Throwing move-assignment in try_pop triggers PopGuard and leaves slot reusable
    ThrowingMoveAssignItem::live_count = 0;
    {
        MPMCQueue<ThrowingMoveAssignItem> mq(2);
        ThrowingMoveAssignItem::move_assigns_until_throw = -1;
        EXPECT_TRUE(mq.try_emplace(10));
        EXPECT_TRUE(mq.try_emplace(20));

        ThrowingMoveAssignItem dst(-1);
        ThrowingMoveAssignItem::move_assigns_until_throw = 0;
        EXPECT_THROW(static_cast<void>(mq.try_pop(dst)), std::runtime_error);
        EXPECT_EQ(mq.size(), 1U);

        ThrowingMoveAssignItem::move_assigns_until_throw = -1;
        EXPECT_TRUE(mq.try_emplace(30));
        EXPECT_TRUE(mq.try_pop(dst));
        EXPECT_EQ(dst.value, 20);
        EXPECT_TRUE(mq.try_pop(dst));
        EXPECT_EQ(dst.value, 30);
        EXPECT_TRUE(mq.empty());
    }
    EXPECT_EQ(ThrowingMoveAssignItem::live_count, 0);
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

TEST(SPSCQueueTest, SmallCapacityWrapAroundStress) {
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kCount = 100'000ULL;
#else
    constexpr std::uint64_t kCount = 500'000ULL;
#endif
    SPSCQueue<std::uint64_t, 4> q;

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
            const std::size_t n =
                static_cast<std::size_t>(std::min<std::uint64_t>(64, kCount - next));
            for (std::size_t i = 0; i < n; ++i) {
                buf[i] = next + i;
            }
            std::size_t pushed = 0;
            while (pushed < n) {
                const std::size_t p =
                    q.push_bulk(std::span<const std::uint64_t>{buf.data() + pushed, n - pushed});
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

TEST(MPMCQueueTest, SmallCapacityHighContentionStress) {
    constexpr std::size_t kProducers = 4;
    constexpr std::size_t kConsumers = 4;
#if defined(ALGOAT_TEST_HAS_TSAN) || defined(ALGOAT_TEST_HAS_ASAN) || !defined(NDEBUG)
    constexpr std::uint64_t kPerProducer = 10'000ULL;
#else
    constexpr std::uint64_t kPerProducer = 50'000ULL;
#endif
    const std::uint64_t kTotalMessages = kProducers * kPerProducer;

    for (const std::size_t cap : {std::size_t{2}, std::size_t{4}}) {
        MPMCQueue<std::uint64_t> q(cap);
        std::atomic<std::size_t> active_producers{kProducers};
        std::atomic<std::uint64_t> consumed_total{0};
        std::atomic<std::uint64_t> consumed_xor{0};

        std::uint64_t expected_xor = 0;
        for (std::uint64_t p = 0; p < kProducers; ++p) {
            for (std::uint64_t s = 0; s < kPerProducer; ++s) {
                expected_xor ^= ((p << 48U) | s);
            }
        }

        std::vector<std::thread> threads;
        threads.reserve(kProducers + kConsumers);
        for (std::size_t p = 0; p < kProducers; ++p) {
            threads.emplace_back([&, p]() {
                const std::uint64_t tag = static_cast<std::uint64_t>(p) << 48U;
                for (std::uint64_t s = 0; s < kPerProducer; ++s) {
                    while (!q.try_push(tag | s)) {
                        std::this_thread::yield();
                    }
                }
                active_producers.fetch_sub(1, std::memory_order_release);
            });
        }
        for (std::size_t c = 0; c < kConsumers; ++c) {
            threads.emplace_back([&]() {
                std::uint64_t local_count = 0;
                std::uint64_t local_xor = 0;
                std::uint64_t val = 0;
                std::vector<std::int64_t> last_seq(kProducers, -1);

                auto record = [&](std::uint64_t item) {
                    const auto producer_id = static_cast<std::size_t>(item >> 48U);
                    const auto seq =
                        static_cast<std::int64_t>(item & ((std::uint64_t{1} << 48U) - 1U));
                    ASSERT_LT(producer_id, kProducers);
                    ASSERT_GT(seq, last_seq[producer_id]);
                    last_seq[producer_id] = seq;
                    ++local_count;
                    local_xor ^= item;
                };

                while (true) {
                    if (q.try_pop(val)) {
                        record(val);
                    } else if (active_producers.load(std::memory_order_acquire) == 0) {
                        while (q.try_pop(val)) {
                            record(val);
                        }
                        break;
                    } else {
                        std::this_thread::yield();
                    }
                }
                consumed_total.fetch_add(local_count, std::memory_order_relaxed);
                consumed_xor.fetch_xor(local_xor, std::memory_order_relaxed);
            });
        }

        for (auto& t : threads) {
            t.join();
        }

        EXPECT_TRUE(q.empty());
        EXPECT_EQ(consumed_total.load(std::memory_order_relaxed), kTotalMessages);
        EXPECT_EQ(consumed_xor.load(std::memory_order_relaxed), expected_xor);
    }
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

    // Pack (producer_id << 48) | seq to verify exact count, XOR, sum, and per-producer FIFO order.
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
            std::vector<std::int64_t> last_seq(kProducers, -1);

            auto record = [&](std::uint64_t item) {
                const auto producer_id = static_cast<std::size_t>(item >> 48U);
                const auto seq =
                    static_cast<std::int64_t>(item & ((std::uint64_t{1} << 48U) - 1U));
                ASSERT_LT(producer_id, kProducers);
                ASSERT_GT(seq, last_seq[producer_id]);
                last_seq[producer_id] = seq;
                ++local_count;
                local_xor ^= item;
                local_sum += item;
            };

            while (true) {
                if (q.try_pop(val)) {
                    record(val);
                } else if (active_producers.load(std::memory_order_acquire) == 0) {
                    // All producers finished; drain any remaining items before exiting.
                    while (q.try_pop(val)) {
                        record(val);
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

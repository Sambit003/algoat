#include "algoat/parallel/parallel_scan.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <gtest/gtest.h>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using algoat::parallel::parallel_filter;
using algoat::parallel::parallel_scan;
using algoat::parallel::parallel_scan_copy;
using algoat::parallel::ScanType;

struct Mat2x2 {
    static constexpr std::int64_t kMod = 1000000007LL;
    std::int64_t a00{1};
    std::int64_t a01{0};
    std::int64_t a10{0};
    std::int64_t a11{1};

    bool operator==(const Mat2x2&) const = default;
};

struct Mat2x2Mul {
    Mat2x2 operator()(const Mat2x2& lhs, const Mat2x2& rhs) const noexcept {
        constexpr std::int64_t kMod = Mat2x2::kMod;
        return Mat2x2{
            (lhs.a00 * rhs.a00 + lhs.a01 * rhs.a10) % kMod,
            (lhs.a00 * rhs.a01 + lhs.a01 * rhs.a11) % kMod,
            (lhs.a10 * rhs.a00 + lhs.a11 * rhs.a10) % kMod,
            (lhs.a10 * rhs.a01 + lhs.a11 * rhs.a11) % kMod,
        };
    }
};

struct NonDefaultConstructible {
    int id;
    int value;

    explicit NonDefaultConstructible(int i, int v) : id(i), value(v) {}
    bool operator==(const NonDefaultConstructible&) const = default;
};

struct DefaultConstructibleNonCopyAssignable {
    const int id{0};
    int value{0};

    DefaultConstructibleNonCopyAssignable() = default;
    DefaultConstructibleNonCopyAssignable(int i, int v) : id(i), value(v) {}
    DefaultConstructibleNonCopyAssignable(const DefaultConstructibleNonCopyAssignable&) = default;
    DefaultConstructibleNonCopyAssignable&
    operator=(const DefaultConstructibleNonCopyAssignable&) = delete;
    bool operator==(const DefaultConstructibleNonCopyAssignable&) const = default;
};

std::vector<std::int64_t> make_sequence(std::size_t n) {
    std::vector<std::int64_t> data(n);
    for (std::size_t i = 0U; i < n; ++i) {
        data[i] = static_cast<std::int64_t>((i * 37U + 13U) % 97U) - 48LL;
    }
    return data;
}

TEST(ParallelScanTest, EmptyAndSingleElement) {
    std::vector<int> empty;
    parallel_scan(empty.begin(), empty.end(), std::plus<>{}, 0, ScanType::Inclusive);
    EXPECT_TRUE(empty.empty());
    parallel_scan(empty.begin(), empty.end(), std::plus<>{}, 42, ScanType::Exclusive);
    EXPECT_TRUE(empty.empty());

    std::vector<int> single_inc = {7};
    parallel_scan(single_inc, std::plus<>{}, 0, ScanType::Inclusive);
    EXPECT_EQ(single_inc, (std::vector<int>{7}));

    std::vector<int> single_exc = {7};
    parallel_scan(single_exc, std::plus<>{}, 99, ScanType::Exclusive);
    EXPECT_EQ(single_exc, (std::vector<int>{99}));
}

TEST(ParallelScanTest, MatchesStdInclusiveAndExclusiveAcrossSizes) {
    const std::vector<std::size_t> sizes = {2U,     7U,     64U,    1023U,  32767U,
                                            32768U, 32769U, 65543U, 150000U};
    for (const std::size_t n : sizes) {
        const auto input = make_sequence(n);

        // Inclusive scan with zero identity
        auto actual_inc = input;
        std::vector<std::int64_t> expected_inc(n);
        std::inclusive_scan(input.begin(), input.end(), expected_inc.begin(), std::plus<>{}, 0LL);
        parallel_scan(actual_inc.begin(), actual_inc.end(), std::plus<>{}, 0LL,
                      ScanType::Inclusive);
        EXPECT_EQ(actual_inc, expected_inc) << "Inclusive mismatch at n=" << n;

        // Inclusive scan with non-zero initial prefix
        auto actual_inc_init = input;
        std::vector<std::int64_t> expected_inc_init(n);
        std::inclusive_scan(input.begin(), input.end(), expected_inc_init.begin(), std::plus<>{},
                            12345LL);
        parallel_scan(actual_inc_init.begin(), actual_inc_init.end(), std::plus<>{}, 12345LL,
                      ScanType::Inclusive);
        EXPECT_EQ(actual_inc_init, expected_inc_init) << "Inclusive(init) mismatch at n=" << n;

        // Exclusive scan with non-zero identity
        auto actual_exc = input;
        std::vector<std::int64_t> expected_exc(n);
        std::exclusive_scan(input.begin(), input.end(), expected_exc.begin(), 12345LL,
                            std::plus<>{});
        parallel_scan(actual_exc.begin(), actual_exc.end(), std::plus<>{}, 12345LL,
                      ScanType::Exclusive);
        EXPECT_EQ(actual_exc, expected_exc) << "Exclusive mismatch at n=" << n;
    }
}

TEST(ParallelScanTest, SimdIntegerTypesAndNonMultipleTailParity) {
    const std::size_t n = 70003U; // Prime > threshold, exercises SIMD loops + scalar tails

    // int32_t
    std::vector<std::int32_t> i32(n);
    for (std::size_t i = 0U; i < n; ++i) {
        i32[i] = static_cast<std::int32_t>((i % 19U) - 9U);
    }
    auto i32_inc = i32;
    std::vector<std::int32_t> i32_inc_exp(n);
    std::inclusive_scan(i32.begin(), i32.end(), i32_inc_exp.begin());
    parallel_scan(i32_inc, std::plus<>{}, std::int32_t{0}, ScanType::Inclusive);
    EXPECT_EQ(i32_inc, i32_inc_exp);

    auto i32_exc = i32;
    std::vector<std::int32_t> i32_exc_exp(n);
    std::exclusive_scan(i32.begin(), i32.end(), i32_exc_exp.begin(), std::int32_t{77});
    parallel_scan(i32_exc, std::plus<std::int32_t>{}, std::int32_t{77}, ScanType::Exclusive);
    EXPECT_EQ(i32_exc, i32_exc_exp);

    // uint32_t
    std::vector<std::uint32_t> u32(n);
    for (std::size_t i = 0U; i < n; ++i) {
        u32[i] = static_cast<std::uint32_t>(i % 101U);
    }
    auto u32_exc = u32;
    std::vector<std::uint32_t> u32_exc_exp(n);
    std::exclusive_scan(u32.begin(), u32.end(), u32_exc_exp.begin(), std::uint32_t{5U});
    parallel_scan(u32_exc, std::plus<>{}, std::uint32_t{5U}, ScanType::Exclusive);
    EXPECT_EQ(u32_exc, u32_exc_exp);

    // uint64_t
    std::vector<std::uint64_t> u64(n);
    for (std::size_t i = 0U; i < n; ++i) {
        u64[i] = static_cast<std::uint64_t>(i * 3U + 1U);
    }
    auto u64_inc = u64;
    std::vector<std::uint64_t> u64_inc_exp(n);
    std::inclusive_scan(u64.begin(), u64.end(), u64_inc_exp.begin());
    parallel_scan(u64_inc, std::plus<std::uint64_t>{}, std::uint64_t{0U}, ScanType::Inclusive);
    EXPECT_EQ(u64_inc, u64_inc_exp);
}

TEST(ParallelScanTest, NonCommutativeMatrixMonoidLargeParallel) {
    const std::size_t n = 80000U;
    std::vector<Mat2x2> input(n);
    for (std::size_t i = 0U; i < n; ++i) {
        input[i] = Mat2x2{
            static_cast<std::int64_t>((i % 7U) + 1U),
            static_cast<std::int64_t>((i * 3U) % 5U),
            static_cast<std::int64_t>((i * 5U) % 11U),
            static_cast<std::int64_t>((i % 9U) + 1U),
        };
    }

    const Mat2x2 id{};
    const Mat2x2Mul mul{};

    auto actual_inc = input;
    std::vector<Mat2x2> expected_inc(n);
    std::inclusive_scan(input.begin(), input.end(), expected_inc.begin(), mul, id);
    parallel_scan(actual_inc.begin(), actual_inc.end(), mul, id, ScanType::Inclusive);
    EXPECT_EQ(actual_inc, expected_inc);

    auto actual_exc = input;
    std::vector<Mat2x2> expected_exc(n);
    std::exclusive_scan(input.begin(), input.end(), expected_exc.begin(), id, mul);
    parallel_scan(actual_exc.begin(), actual_exc.end(), mul, id, ScanType::Exclusive);
    EXPECT_EQ(actual_exc, expected_exc);
}

TEST(ParallelScanTest, NonCommutativeStringConcatenation) {
    const std::vector<std::string> input = {"a", "b", "c", "d", "e", "f", "g", "h"};
    auto concat = [](const std::string& lhs, const std::string& rhs) { return lhs + rhs; };

    auto actual_inc = input;
    std::vector<std::string> expected_inc(input.size());
    std::inclusive_scan(input.begin(), input.end(), expected_inc.begin(), concat, std::string{});
    parallel_scan(actual_inc, concat, std::string{}, ScanType::Inclusive);
    EXPECT_EQ(actual_inc, expected_inc);

    auto actual_exc = input;
    std::vector<std::string> expected_exc(input.size());
    std::exclusive_scan(input.begin(), input.end(), expected_exc.begin(), std::string{"^"},
                        concat);
    parallel_scan(actual_exc, concat, std::string{"^"}, ScanType::Exclusive);
    EXPECT_EQ(actual_exc, expected_exc);
}

TEST(ParallelScanTest, WorkEfficiencyStrictlyBoundedByTwoN) {
    const std::size_t n = 200000U;
    std::atomic<std::size_t> op_calls{0U};
    auto counting_add = [&op_calls](std::int64_t lhs, std::int64_t rhs) {
        op_calls.fetch_add(1U, std::memory_order_relaxed);
        return lhs + rhs;
    };

    auto data_inc = make_sequence(n);
    std::vector<std::int64_t> expected_inc(n);
    std::inclusive_scan(data_inc.begin(), data_inc.end(), expected_inc.begin());
    parallel_scan(data_inc.begin(), data_inc.end(), counting_add, 0LL, ScanType::Inclusive);
    EXPECT_EQ(data_inc, expected_inc);
    EXPECT_LE(op_calls.load(std::memory_order_relaxed), 2U * n);

    op_calls.store(0U, std::memory_order_relaxed);
    auto data_exc = make_sequence(n);
    std::vector<std::int64_t> expected_exc(n);
    std::exclusive_scan(data_exc.begin(), data_exc.end(), expected_exc.begin(), 0LL);
    parallel_scan(data_exc.begin(), data_exc.end(), counting_add, 0LL, ScanType::Exclusive);
    EXPECT_EQ(data_exc, expected_exc);
    EXPECT_LE(op_calls.load(std::memory_order_relaxed), 2U * n);
}

TEST(ParallelScanTest, ScanCopyOutOfPlaceAliasedAndDeque) {
    const std::size_t n = 90000U;
    const auto input = make_sequence(n);
    std::vector<std::int64_t> expected_exc(n);
    std::exclusive_scan(input.begin(), input.end(), expected_exc.begin(), 17LL);

    // Out-of-place vector copy
    std::vector<std::int64_t> out(n, 0LL);
    auto end_it = parallel_scan_copy(input.begin(), input.end(), out.begin(), std::plus<>{}, 17LL,
                                     ScanType::Exclusive);
    EXPECT_EQ(end_it, out.end());
    EXPECT_EQ(out, expected_exc);

    // Aliased in-place (d_first == first)
    auto aliased = input;
    auto alias_end = parallel_scan_copy(aliased.begin(), aliased.end(), aliased.begin(),
                                        std::plus<>{}, 17LL, ScanType::Exclusive);
    EXPECT_EQ(alias_end, aliased.end());
    EXPECT_EQ(aliased, expected_exc);

    // Non-contiguous random-access container (std::deque)
    std::deque<std::int64_t> dq_in(input.begin(), input.end());
    std::deque<std::int64_t> dq_out(n, 0LL);
    auto dq_end = parallel_scan_copy(dq_in.begin(), dq_in.end(), dq_out.begin(), std::plus<>{},
                                     17LL, ScanType::Exclusive);
    EXPECT_EQ(dq_end, dq_out.end());
    EXPECT_TRUE(std::equal(dq_out.begin(), dq_out.end(), expected_exc.begin()));
}

TEST(ParallelFilterTest, EdgeCasesOrderPreservationAndSinglePredicateEval) {
    const std::vector<int> empty;
    EXPECT_TRUE(parallel_filter(std::span<const int>{empty}, [](int x) { return x > 0; }).empty());

    const std::size_t n = 120000U;
    std::vector<int> data(n);
    std::iota(data.begin(), data.end(), 0);

    // All false
    auto none = parallel_filter(data, [](int) { return false; });
    EXPECT_TRUE(none.empty());

    // All true
    auto all = parallel_filter(data, [](int) { return true; });
    EXPECT_EQ(all, data);

    // Order-preserving filter with exact single evaluation per element
    std::atomic<std::size_t> eval_count{0U};
    auto pred = [&eval_count](int x) {
        eval_count.fetch_add(1U, std::memory_order_relaxed);
        return (x % 7 == 0) || (x % 13 == 0);
    };
    auto actual = parallel_filter(std::span<const int>{data}, pred);
    EXPECT_EQ(eval_count.load(std::memory_order_relaxed), n);

    std::vector<int> expected;
    std::copy_if(data.begin(), data.end(), std::back_inserter(expected),
                 [](int x) { return (x % 7 == 0) || (x % 13 == 0); });
    EXPECT_EQ(actual, expected);
}

TEST(ParallelFilterTest, SupportsNonDefaultConstructibleTypes) {
    const std::size_t n = 80000U;
    std::vector<NonDefaultConstructible> items;
    items.reserve(n);
    for (std::size_t i = 0U; i < n; ++i) {
        items.emplace_back(static_cast<int>(i), static_cast<int>(i * 3U));
    }

    auto pred = [](const NonDefaultConstructible& item) { return (item.id % 5) == 0; };
    auto actual = parallel_filter(std::span<const NonDefaultConstructible>{items}, pred);

    std::vector<NonDefaultConstructible> expected;
    std::copy_if(items.begin(), items.end(), std::back_inserter(expected), pred);
    EXPECT_EQ(actual, expected);
}

TEST(ParallelFilterTest, SupportsDefaultConstructibleNonCopyAssignableTypes) {
    static_assert(std::is_default_constructible_v<DefaultConstructibleNonCopyAssignable>);
    static_assert(!std::is_copy_assignable_v<DefaultConstructibleNonCopyAssignable>);

    const std::size_t n = 60000U;
    std::vector<DefaultConstructibleNonCopyAssignable> items;
    items.reserve(n);
    for (std::size_t i = 0U; i < n; ++i) {
        items.emplace_back(static_cast<int>(i), static_cast<int>(i * 2U));
    }

    auto pred = [](const DefaultConstructibleNonCopyAssignable& item) {
        return (item.id % 7) == 0;
    };
    auto actual =
        parallel_filter(std::span<const DefaultConstructibleNonCopyAssignable>{items}, pred);

    std::vector<DefaultConstructibleNonCopyAssignable> expected;
    std::copy_if(items.begin(), items.end(), std::back_inserter(expected), pred);
    EXPECT_EQ(actual, expected);
}

TEST(ParallelScanTest, PropagatesWorkerExceptionsAndRemainsHealthy) {
    const std::size_t n = 80000U;
    std::vector<int> data(n, 1);

    EXPECT_THROW(
        parallel_scan(
            data.begin(), data.end(),
            [](int a, int b) -> int {
                if (a + b > 100) {
                    throw std::runtime_error("scan worker failure");
                }
                return a + b;
            },
            0, ScanType::Inclusive),
        std::runtime_error);

    EXPECT_THROW((void)parallel_filter(std::span<const int>{data},
                                       [](int x) -> bool {
                                           if (x == 1) {
                                               throw std::logic_error("filter worker failure");
                                           }
                                           return true;
                                       }),
                 std::logic_error);

    // Pool must remain completely healthy after exceptions.
    std::vector<int> recovery(n, 1);
    parallel_scan(recovery, std::plus<>{}, 0, ScanType::Inclusive);
    EXPECT_EQ(recovery.front(), 1);
    EXPECT_EQ(recovery.back(), static_cast<int>(n));
}

TEST(ParallelScanTest, NestedParallelCallDoesNotDeadlock) {
    const std::size_t n = 40000U;
    std::vector<int> data(n);
    std::iota(data.begin(), data.end(), 0);

    auto filtered = parallel_filter(data, [](int x) {
        if (x == 100 || x == 20000) {
            std::vector<int> inner(40000U, 1);
            parallel_scan(inner, std::plus<>{}, 0, ScanType::Inclusive);
            return inner.back() == 40000;
        }
        return (x % 1000) == 0;
    });
    EXPECT_FALSE(filtered.empty());
}

TEST(ParallelScanTest, ConcurrentExternalCallersAndAlternatingActiveCounts) {
    auto& pool = algoat::parallel::detail::ParallelWorkerPool::instance();
    const std::size_t full_tiles = std::max<std::size_t>(4U, pool.num_workers() * 4U);

    // Rapidly alternate active worker counts (2 vs full) to stress wake_mtx_/generation_ snapshot.
    for (int iter = 0; iter < 64; ++iter) {
        const std::size_t tiles = (iter % 2 == 0) ? 2U : full_tiles;
        std::vector<std::atomic<int>> visited(tiles);
        for (auto& v : visited) {
            v.store(0, std::memory_order_relaxed);
        }
        pool.parallel_for_tiles(
            tiles, [&](std::size_t t) { visited[t].fetch_add(1, std::memory_order_relaxed); });
        for (std::size_t t = 0U; t < tiles; ++t) {
            EXPECT_EQ(visited[t].load(std::memory_order_relaxed), 1);
        }
    }

    // Multiple external caller threads invoking parallel_scan and parallel_filter concurrently.
    constexpr std::size_t kCallers = 4U;
    constexpr std::size_t kN = 45000U;
    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (std::size_t c = 0U; c < kCallers; ++c) {
        callers.emplace_back([c]() {
            for (int r = 0; r < 6; ++r) {
                std::vector<std::int64_t> buf(kN, 1LL);
                parallel_scan(buf, std::plus<>{}, static_cast<std::int64_t>(c),
                              ScanType::Inclusive);
                EXPECT_EQ(buf.front(), static_cast<std::int64_t>(c) + 1LL);
                EXPECT_EQ(buf.back(), static_cast<std::int64_t>(c) + static_cast<std::int64_t>(kN));

                auto evens = parallel_filter(std::span<const std::int64_t>{buf},
                                             [](std::int64_t v) { return (v % 2LL) == 0LL; });
                EXPECT_EQ(evens.size(), kN / 2U);
            }
        });
    }
    for (auto& t : callers) {
        t.join();
    }
}

} // namespace

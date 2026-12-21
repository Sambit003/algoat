#include "../core/pmr_test_helpers.hpp"
#include "algoat/dp/smawk.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

ALGOAT_INSTALL_GLOBAL_ALLOC_COUNTER()

namespace {

using algoat::dp::monge_dp_1d;
using algoat::dp::MongeMatrixOracle;
using algoat::dp::smawk;

template <typename CostFn, typename ValueType>
std::vector<ValueType> brute_force_1d_dp(std::size_t n, CostFn&& cost, ValueType base_case) {
    if (n == 0) {
        return {};
    }
    std::vector<ValueType> dp(n, base_case);
    for (std::size_t i = 1; i < n; ++i) {
        ValueType best = dp[0] + static_cast<ValueType>(cost(0, i));
        for (std::size_t j = 1; j < i; ++j) {
            const ValueType cand = dp[j] + static_cast<ValueType>(cost(j, i));
            if (cand < best) {
                best = cand;
            }
        }
        dp[i] = best;
    }
    return dp;
}

template <typename Oracle>
std::vector<std::size_t> brute_force_row_minima(std::size_t num_rows, std::size_t num_cols,
                                                Oracle&& oracle) {
    std::vector<std::size_t> ans(num_rows, 0);
    for (std::size_t r = 0; r < num_rows; ++r) {
        std::size_t best_c = 0;
        auto best_v = oracle(r, 0);
        for (std::size_t c = 1; c < num_cols; ++c) {
            auto v = oracle(r, c);
            if (v < best_v) {
                best_v = v;
                best_c = c;
            }
        }
        ans[r] = best_c;
    }
    return ans;
}

// Generates a random Monge matrix via canonical decomposition:
// A[i][j] = u[i] + v[j] - sum_{p < i, q < j} D[p][q], where D[p][q] >= 0.
std::vector<std::vector<std::int64_t>> make_random_monge_matrix(std::size_t rows, std::size_t cols,
                                                                std::mt19937_64& rng,
                                                                bool allow_zeros = true) {
    std::uniform_int_distribution<std::int64_t> uv_dist(-50, 50);
    std::uniform_int_distribution<std::int64_t> d_dist(0, allow_zeros ? 5 : 10);

    std::vector<std::int64_t> u(rows);
    std::vector<std::int64_t> v(cols);
    for (auto& x : u) {
        x = uv_dist(rng);
    }
    for (auto& y : v) {
        y = uv_dist(rng);
    }

    std::vector<std::vector<std::int64_t>> pref(rows, std::vector<std::int64_t>(cols, 0));
    for (std::size_t i = 1; i < rows; ++i) {
        for (std::size_t j = 1; j < cols; ++j) {
            const std::int64_t d = allow_zeros ? d_dist(rng) : (1 + d_dist(rng));
            pref[i][j] = d + pref[i - 1][j] + pref[i][j - 1] - pref[i - 1][j - 1];
        }
    }

    std::vector<std::vector<std::int64_t>> mat(rows, std::vector<std::int64_t>(cols, 0));
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            mat[i][j] = u[i] + v[j] - pref[i][j];
        }
    }
    return mat;
}

TEST(SmawkTest, ConceptSatisfaction) {
    auto valid_double = [](std::size_t r, std::size_t c) -> double {
        return static_cast<double>(r + c);
    };
    auto valid_int = [](std::size_t r, std::size_t c) -> int {
        return static_cast<int>(r) - static_cast<int>(c);
    };
    auto wrong_arity = [](std::size_t r) -> double { return static_cast<double>(r); };
    auto wrong_return = [](std::size_t, std::size_t) -> void {};

    static_assert(MongeMatrixOracle<decltype(valid_double), double>);
    static_assert(MongeMatrixOracle<decltype(valid_double)&, double>);
    static_assert(MongeMatrixOracle<const decltype(valid_double)&, double>);
    static_assert(MongeMatrixOracle<decltype(valid_int), int>);
    static_assert(MongeMatrixOracle<decltype(valid_int), double>);
    static_assert(!MongeMatrixOracle<decltype(wrong_arity), double>);
    static_assert(!MongeMatrixOracle<decltype(wrong_return), double>);
    static_assert(!MongeMatrixOracle<int, double>);
    SUCCEED();
}

TEST(SmawkTest, EmptyAndSingleDimensionBaseCases) {
    std::size_t calls = 0;
    auto oracle = [&](std::size_t r, std::size_t c) -> int {
        ++calls;
        return static_cast<int>(r) + static_cast<int>(c);
    };

    EXPECT_TRUE(smawk(0, 0, oracle).empty());
    EXPECT_TRUE(smawk(0, 5, oracle).empty());
    EXPECT_EQ(calls, 0U);

    EXPECT_THROW((void)smawk(3, 0, oracle), std::invalid_argument);
    EXPECT_EQ(calls, 0U);

    EXPECT_EQ(smawk(5, 1, oracle), (std::vector<std::size_t>{0, 0, 0, 0, 0}));
    EXPECT_EQ(calls, 0U);

    const std::vector<int> row = {9, 4, 2, 2, 7, 2, 5};
    auto single_row_oracle = [&](std::size_t r, std::size_t c) -> int {
        EXPECT_EQ(r, 0U);
        return row[c];
    };
    EXPECT_EQ(smawk(1, row.size(), single_row_oracle), (std::vector<std::size_t>{2}));
}

TEST(SmawkTest, TieBreakingLeftmostMinimumCounterexamples) {
    // Counterexample 1: [[5, 5], [10, 1]] -> leftmost minima must be [0, 1]
    {
        const std::vector<std::vector<int>> m = {{5, 5}, {10, 1}};
        auto res = smawk(2, 2, [&](std::size_t r, std::size_t c) { return m[r][c]; });
        EXPECT_EQ(res, (std::vector<std::size_t>{0, 1}));
    }
    // Counterexample 2 (forces REDUCE): [[5, 5, 6], [10, 1, 2]] -> [0, 1]
    {
        const std::vector<std::vector<int>> m = {{5, 5, 6}, {10, 1, 2}};
        auto res = smawk(2, 3, [&](std::size_t r, std::size_t c) { return m[r][c]; });
        EXPECT_EQ(res, (std::vector<std::size_t>{0, 1}));
    }
    // Counterexample 3 (non-Monge TM): [[0, 0], [0, 1]] -> [0, 0]
    {
        const std::vector<std::vector<int>> m = {{0, 0}, {0, 1}};
        auto res = smawk(2, 2, [&](std::size_t r, std::size_t c) { return m[r][c]; });
        EXPECT_EQ(res, (std::vector<std::size_t>{0, 0}));
    }
    // Constant matrix (all ties): every row must pick leftmost column 0
    {
        auto res = smawk(17, 29, [](std::size_t, std::size_t) { return 42; });
        EXPECT_EQ(res, std::vector<std::size_t>(17, 0));
    }
}

TEST(SmawkTest, NonMongeTotallyMonotoneMatrices) {
    // [[1, 2], [10, 100]] is totally monotone (min cols [0, 0]) but not Monge (1+100 > 2+10)
    const std::vector<std::vector<int>> m1 = {{1, 2}, {10, 100}};
    EXPECT_EQ(smawk(2, 2, [&](std::size_t r, std::size_t c) { return m1[r][c]; }),
              (std::vector<std::size_t>{0, 0}));

    // Exponentially scaled row-monotonic matrix (TM, not Monge):
    // M[r][c] = exp(r) * |c - target[r]| where target[r] is non-decreasing.
    const std::vector<std::size_t> targets = {0, 0, 2, 5, 5, 9, 14, 14, 19};
    auto tm_oracle = [&](std::size_t r, std::size_t c) -> double {
        const double scale = std::pow(3.0, static_cast<double>(r));
        const double diff = std::abs(static_cast<double>(c) - static_cast<double>(targets[r]));
        return scale * diff;
    };
    EXPECT_EQ(smawk(targets.size(), 20, tm_oracle), targets);
}

TEST(SmawkTest, AllSmallShapesMatchBruteForce) {
    std::mt19937_64 rng(0x51A0C123ULL);
    for (std::size_t rows = 1; rows <= 25; ++rows) {
        for (std::size_t cols : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
                                 std::size_t{5}, std::size_t{7}, std::size_t{8}, std::size_t{15},
                                 std::size_t{16}, std::size_t{25}, std::size_t{37}}) {
            const auto mat = make_random_monge_matrix(rows, cols, rng, true);
            auto oracle = [&](std::size_t r, std::size_t c) { return mat[r][c]; };
            const auto actual = smawk(rows, cols, oracle);
            const auto expected = brute_force_row_minima(rows, cols, oracle);
            ASSERT_EQ(actual, expected) << "Mismatch for shape " << rows << "x" << cols;
        }
    }
}

TEST(SmawkTest, CustomLessOnlyTypeAndMoveOnlyOracle) {
    struct LessOnlyCost {
        std::int64_t value;
        bool operator<(const LessOnlyCost& other) const noexcept {
            return value < other.value;
        }
    };

    auto shift = std::make_unique<std::int64_t>(7);
    auto move_only_oracle = [p = std::move(shift)](std::size_t r, std::size_t c) -> LessOnlyCost {
        const std::int64_t d = static_cast<std::int64_t>(c) - static_cast<std::int64_t>(2 * r) - *p;
        return LessOnlyCost{d * d};
    };

    const auto actual = smawk(12, 40, std::move(move_only_oracle));
    for (std::size_t r = 0; r < 12; ++r) {
        const std::size_t expected = std::min<std::size_t>(2 * r + 7, 39);
        EXPECT_EQ(actual[r], expected);
    }
}

TEST(SmawkTest, LinearOracleEvaluationComplexity) {
    auto count_calls = [](std::size_t rows, std::size_t cols) -> std::size_t {
        std::size_t calls = 0;
        auto oracle = [&](std::size_t r, std::size_t c) -> std::int64_t {
            ++calls;
            const std::int64_t dr = static_cast<std::int64_t>(r);
            const std::int64_t dc = static_cast<std::int64_t>(c);
            const std::int64_t diff = dc - dr;
            return diff * diff;
        };
        const auto res = smawk(rows, cols, oracle);
        EXPECT_EQ(res.size(), rows);
        for (std::size_t r = 0; r < rows; ++r) {
            EXPECT_EQ(res[r], std::min(r, cols - 1));
        }
        return calls;
    };

    // Square, wide, and tall shapes must all stay strictly O(N + M)
    const std::size_t sq_calls = count_calls(4096, 4096);
    EXPECT_LE(sq_calls, 10U * (4096U + 4096U));

    const std::size_t wide_calls = count_calls(256, 16384);
    EXPECT_LE(wide_calls, 10U * (256U + 16384U));

    const std::size_t tall_calls = count_calls(16384, 256);
    EXPECT_LE(tall_calls, 10U * (16384U + 256U));
}

TEST(SmawkTest, ZeroExtraHeapAllocationsOutsideOutputVector) {
    auto oracle = [](std::size_t r, std::size_t c) -> std::int64_t {
        const std::int64_t d = static_cast<std::int64_t>(c) - static_cast<std::int64_t>(r);
        return d * d;
    };

#if !defined(__SANITIZE_ADDRESS__) &&                                                              \
    (!defined(__has_feature) || !__has_feature(address_sanitizer)) &&                              \
    (!defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0)
    for (const auto [rows, cols] : std::vector<std::pair<std::size_t, std::size_t>>{
             {16, 16}, {100, 500}, {500, 100}, {4096, 4096}, {50000, 50000}}) {
        algoat::testing::ScopedGlobalAllocTracker tracker;
        auto res = smawk(rows, cols, oracle);
        const std::size_t allocs = tracker.count();
        EXPECT_EQ(res.size(), rows);
        // Exactly 1 heap allocation: the returned output std::vector<std::size_t> itself.
        EXPECT_EQ(allocs, 1U) << "Unexpected extra heap allocations for " << rows << "x" << cols;
    }
#else
    auto res = smawk(1024, 1024, oracle);
    EXPECT_EQ(res.size(), 1024U);
#endif
}

TEST(MongeDp1DTest, BaseCasesAndValueTypes) {
    std::size_t calls = 0;
    auto cost = [&](std::size_t j, std::size_t i) -> double {
        ++calls;
        EXPECT_LT(j, i);
        const double d = static_cast<double>(i - j);
        return d * d + 5.0;
    };

    // n == 0 -> empty, 0 calls
    EXPECT_TRUE(monge_dp_1d(0, cost).empty());
    EXPECT_EQ(calls, 0U);

    // n == 1 -> {base_case}, 0 calls
    EXPECT_EQ(monge_dp_1d(1, cost, 12.5), (std::vector<double>{12.5}));
    EXPECT_EQ(calls, 0U);

    // n == 2 -> {base_case, base_case + cost(0, 1)}
    const auto dp2 = monge_dp_1d(2, cost, 10.0);
    ASSERT_EQ(dp2.size(), 2U);
    EXPECT_DOUBLE_EQ(dp2[0], 10.0);
    EXPECT_DOUBLE_EQ(dp2[1], 16.0);

    // Deduced int64_t via base_case
    auto int_cost = [](std::size_t j, std::size_t i) -> std::int64_t {
        const auto d = static_cast<std::int64_t>(i - j);
        return d * d + 3;
    };
    const auto dp_i64 = monge_dp_1d(10, int_cost, std::int64_t{-7});
    const auto exp_i64 = brute_force_1d_dp(10, int_cost, std::int64_t{-7});
    EXPECT_EQ(dp_i64, exp_i64);
}

TEST(MongeDp1DTest, QuadraticAndNegativeAndAllTiesMatchNaiveDP) {
    // Sweep small-to-medium sizes covering all Galil-Park branches (Branch A, Branch B, resets)
    for (std::size_t n :
         {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5}, std::size_t{7},
          std::size_t{16}, std::size_t{31}, std::size_t{64}, std::size_t{129}}) {
        for (const std::int64_t offset : {std::int64_t{-50}, std::int64_t{0}, std::int64_t{1},
                                          std::int64_t{10}, std::int64_t{100}}) {
            auto cost = [offset](std::size_t j, std::size_t i) -> std::int64_t {
                const auto d = static_cast<std::int64_t>(i - j);
                return d * d - 4 * d + offset;
            };
            const auto actual = monge_dp_1d(n, cost, std::int64_t{0});
            const auto expected = brute_force_1d_dp(n, cost, std::int64_t{0});
            ASSERT_EQ(actual, expected) << "n=" << n << " offset=" << offset;
        }
    }

    // All-ties constant cost
    auto zero_cost = [](std::size_t, std::size_t) -> std::int64_t { return 0; };
    EXPECT_EQ(monge_dp_1d(50, zero_cost, std::int64_t{42}), std::vector<std::int64_t>(50, 42));

    // Strictly linear cost (every transition ties on sums)
    auto linear_cost = [](std::size_t j, std::size_t i) -> std::int64_t {
        return 3 * static_cast<std::int64_t>(i - j);
    };
    const auto actual_lin = monge_dp_1d(60, linear_cost, std::int64_t{5});
    const auto expected_lin = brute_force_1d_dp(60, linear_cost, std::int64_t{5});
    EXPECT_EQ(actual_lin, expected_lin);
}

TEST(MongeDp1DTest, KnuthPlassLineBreakingAndLargeWorkspaceFallback) {
    // Classic 1D Monge DP: partition words with quadratic badness (W - sum)^2.
    // Size 2500 exercises both stack buffer (<= 2048) and heap workspace fallback (> 2048).
    std::mt19937_64 rng(0xCAFEBABEULL);
    std::uniform_int_distribution<std::int64_t> word_len(1, 12);

    const std::size_t num_words = 250;
    std::vector<std::int64_t> prefix(num_words + 1, 0);
    for (std::size_t i = 0; i < num_words; ++i) {
        prefix[i + 1] = prefix[i] + word_len(rng);
    }
    constexpr std::int64_t kLineWidth = 40;
    auto cost = [&](std::size_t j, std::size_t i) -> std::int64_t {
        const std::int64_t slack = kLineWidth - (prefix[i] - prefix[j]);
        return slack * slack;
    };

    const auto actual = monge_dp_1d(prefix.size(), cost, std::int64_t{0});
    const auto expected = brute_force_1d_dp(prefix.size(), cost, std::int64_t{0});
    EXPECT_EQ(actual, expected);

    // Exercise n > 2048 (heap workspace path) with closed-form verifiable cost:
    // cost(j, i) = (i - j)^2 + 100 -> optimal jump length is 10 (cost 200 per 10 steps => 20/step).
    constexpr std::size_t kLargeN = 2501;
    std::size_t calls = 0;
    auto large_cost = [&](std::size_t j, std::size_t i) -> std::int64_t {
        ++calls;
        const auto d = static_cast<std::int64_t>(i - j);
        return d * d + 100;
    };
    const auto dp_large = monge_dp_1d(kLargeN, large_cost, std::int64_t{0});
    ASSERT_EQ(dp_large.size(), kLargeN);
    // For i = 10 * k, optimal cost is 200 * k = 20 * i
    for (std::size_t k = 0; k <= 250; ++k) {
        EXPECT_EQ(dp_large[10 * k], static_cast<std::int64_t>(200 * k));
    }
    // Strictly linear O(N) oracle calls
    EXPECT_LE(calls, 40U * kLargeN);

#if !defined(__SANITIZE_ADDRESS__) &&                                                              \
    (!defined(__has_feature) || !__has_feature(address_sanitizer)) &&                              \
    (!defined(_ITERATOR_DEBUG_LEVEL) || _ITERATOR_DEBUG_LEVEL == 0)
    {
        algoat::testing::ScopedGlobalAllocTracker tracker;
        auto dp_small = monge_dp_1d(1024, large_cost, std::int64_t{0});
        const std::size_t allocs = tracker.count();
        EXPECT_EQ(dp_small.size(), 1024U);
        // Inline stack workspace: only dp itself allocates on the heap.
        EXPECT_EQ(allocs, 1U);
    }
    {
        algoat::testing::ScopedGlobalAllocTracker tracker;
        auto dp_big = monge_dp_1d(4096, large_cost, std::int64_t{0});
        const std::size_t allocs = tracker.count();
        EXPECT_EQ(dp_big.size(), 4096U);
        // Only dp + 1 reusable workspace buffer (size n / 2).
        EXPECT_EQ(allocs, 2U);
    }
#endif
}

std::int64_t quadratic_fn_ptr(std::size_t r, std::size_t c) {
    const auto d = static_cast<std::int64_t>(c) - static_cast<std::int64_t>(r);
    return d * d;
}

TEST(SmawkTest, FunctionPointerConstLambdaAndDefensiveNonMongeSafety) {
    // Raw function pointer oracle
    const auto fp_res = smawk(16, 16, &quadratic_fn_ptr);
    for (std::size_t r = 0; r < 16; ++r) {
        EXPECT_EQ(fp_res[r], r);
    }

    // Const lambda returning const reference
    const std::vector<std::vector<int>> mat = {{1, 4, 9}, {4, 1, 4}, {9, 4, 1}};
    const auto ref_oracle = [&mat](std::size_t r, std::size_t c) -> const int& {
        return mat[r][c];
    };
    EXPECT_EQ(smawk(3, 3, ref_oracle), (std::vector<std::size_t>{0, 1, 2}));

    // Non-Monge adversarial input must never trigger OOB or UB, returning valid indices in [0, M)
    std::mt19937_64 rng(0xBADF00DULL);
    std::uniform_int_distribution<int> dist(-1000, 1000);
    std::vector<int> noise(33 * 41);
    for (int& v : noise) {
        v = dist(rng);
    }
    const auto noise_res =
        smawk(33, 41, [&](std::size_t r, std::size_t c) { return noise[r * 41 + c]; });
    ASSERT_EQ(noise_res.size(), 33U);
    for (std::size_t col : noise_res) {
        EXPECT_LT(col, 41U);
    }
}

TEST(MongeDp1DTest, RandomMongeMatricesMatchNaiveDP) {
    std::mt19937_64 rng(0xDEADBEEFULL);
    for (std::size_t n :
         {std::size_t{3}, std::size_t{8}, std::size_t{17}, std::size_t{45}, std::size_t{90}}) {
        // Generate an n x n Monge matrix A[j][i] and evaluate cost(j, i) = A[j][i] for j < i.
        const auto mat = make_random_monge_matrix(n, n, rng, true);
        auto cost = [&](std::size_t j, std::size_t i) -> std::int64_t {
            EXPECT_LT(j, i);
            return mat[j][i];
        };
        const auto actual = monge_dp_1d(n, cost, std::int64_t{13});
        const auto expected = brute_force_1d_dp(n, cost, std::int64_t{13});
        ASSERT_EQ(actual, expected) << "Mismatch for random Monge 1D DP n=" << n;
    }
}

} // namespace

#include "algoat/dp/smawk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <vector>

namespace {

using algoat::dp::monge_dp_1d;
using algoat::dp::smawk;

// Constructs an arbitrary Monge matrix from row shifts u, column shifts v, and
// non-negative mixed second differences D >= 0:
//   A[i][j] = u[i] + v[j] - sum_{p < i, q < j} D[p][q]
// Every finite Monge matrix admits this exact canonical decomposition.
std::vector<std::vector<std::int64_t>> gen_monge_matrix(std::size_t rows, std::size_t cols) {
    std::vector<std::int64_t> u(rows);
    std::vector<std::int64_t> v(cols);
    for (std::size_t i = 0; i < rows; ++i) {
        u[i] = *rc::gen::inRange<std::int64_t>(-500, 501);
    }
    for (std::size_t j = 0; j < cols; ++j) {
        v[j] = *rc::gen::inRange<std::int64_t>(-500, 501);
    }

    const bool heavy_ties = *rc::gen::arbitrary<bool>();
    std::vector<std::vector<std::int64_t>> pref(rows, std::vector<std::int64_t>(cols, 0));
    for (std::size_t i = 1; i < rows; ++i) {
        for (std::size_t j = 1; j < cols; ++j) {
            const std::int64_t d = heavy_ties ? *rc::gen::inRange<std::int64_t>(0, 2)
                                              : *rc::gen::inRange<std::int64_t>(0, 25);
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

TEST(SmawkPBT, RowMinimaExactParityAndMonotonicity) {
    rc::check("smawk matches O(NM) brute-force leftmost row minima on arbitrary Monge matrices",
              []() {
                  const auto rows = *rc::gen::inRange<std::size_t>(0, 65);
                  const auto cols = *rc::gen::inRange<std::size_t>(1, 65);

                  if (rows == 0) {
                      std::size_t calls = 0;
                      const auto res = smawk(0, cols, [&](std::size_t, std::size_t) -> int {
                          ++calls;
                          return 0;
                      });
                      RC_ASSERT(res.empty());
                      RC_ASSERT(calls == 0U);
                      return;
                  }

                  const auto mat = gen_monge_matrix(rows, cols);
                  std::size_t calls = 0;
                  auto oracle = [&](std::size_t r, std::size_t c) -> std::int64_t {
                      ++calls;
                      return mat[r][c];
                  };

                  const auto actual = smawk(rows, cols, oracle);
                  RC_ASSERT(actual.size() == rows);

                  // Verify exact leftmost minimum parity against O(NM) brute force
                  for (std::size_t r = 0; r < rows; ++r) {
                      std::size_t expected_col = 0;
                      std::int64_t best_val = mat[r][0];
                      for (std::size_t c = 1; c < cols; ++c) {
                          if (mat[r][c] < best_val) {
                              best_val = mat[r][c];
                              expected_col = c;
                          }
                      }
                      RC_ASSERT(actual[r] == expected_col);
                      if (r > 0) {
                          RC_ASSERT(actual[r - 1] <= actual[r]);
                      }
                  }

                  // Verify strict linear oracle call upper bound
                  RC_ASSERT(calls <= 10U * (rows + cols));
              });
}

TEST(SmawkPBT, ExtremeAspectRatiosMatchBruteForce) {
    rc::check("smawk handles wide (M >> N) and tall (N >> M) Monge matrices", []() {
        const bool wide = *rc::gen::arbitrary<bool>();
        const std::size_t rows =
            wide ? *rc::gen::inRange<std::size_t>(1, 12) : *rc::gen::inRange<std::size_t>(20, 100);
        const std::size_t cols =
            wide ? *rc::gen::inRange<std::size_t>(20, 100) : *rc::gen::inRange<std::size_t>(1, 12);

        const auto mat = gen_monge_matrix(rows, cols);
        const auto actual =
            smawk(rows, cols, [&](std::size_t r, std::size_t c) { return mat[r][c]; });
        RC_ASSERT(actual.size() == rows);

        for (std::size_t r = 0; r < rows; ++r) {
            std::size_t best_c = 0;
            for (std::size_t c = 1; c < cols; ++c) {
                if (mat[r][c] < mat[r][best_c]) {
                    best_c = c;
                }
            }
            RC_ASSERT(actual[r] == best_c);
        }
    });
}

template <typename CostFn>
std::vector<std::int64_t> naive_dp_1d(std::size_t n, CostFn&& cost, std::int64_t base_case) {
    std::vector<std::int64_t> expected(n, base_case);
    for (std::size_t i = 1; i < n; ++i) {
        std::int64_t best = expected[0] + cost(0, i);
        for (std::size_t j = 1; j < i; ++j) {
            best = std::min(best, expected[j] + cost(j, i));
        }
        expected[i] = best;
    }
    return expected;
}

TEST(SmawkPBT, MongeDp1DMatchesNaiveQuadraticDP) {
    rc::check("monge_dp_1d matches naive O(N^2) DP on arbitrary Monge cost matrices", []() {
        const auto n = *rc::gen::inRange<std::size_t>(0, 80);
        const auto base_case = *rc::gen::inRange<std::int64_t>(-1000, 1001);

        if (n == 0) {
            const auto res = monge_dp_1d(
                0, [](std::size_t, std::size_t) -> std::int64_t { return 0; }, base_case);
            RC_ASSERT(res.empty());
            return;
        }

        const auto mat = gen_monge_matrix(n, n);
        std::size_t calls = 0;
        auto cost = [&](std::size_t j, std::size_t i) -> std::int64_t {
            RC_ASSERT(j < i);
            RC_ASSERT(i < n);
            ++calls;
            return mat[j][i];
        };

        const auto actual = monge_dp_1d(n, cost, base_case);
        RC_ASSERT(actual.size() == n);

        const auto expected =
            naive_dp_1d(n, [&](std::size_t j, std::size_t i) { return mat[j][i]; }, base_case);

        RC_ASSERT(actual == expected);
        if (n <= 1) {
            RC_ASSERT(calls == 0U);
        }
    });
}

TEST(SmawkPBT, MongeDp1DConvexPrefixPenaltyMatchesNaiveDP) {
    rc::check("monge_dp_1d matches naive DP on convex prefix-sum partition costs", []() {
        const auto n = *rc::gen::inRange<std::size_t>(1, 75);
        std::vector<std::int64_t> pref(n, 0);
        for (std::size_t i = 1; i < n; ++i) {
            pref[i] = pref[i - 1] + *rc::gen::inRange<std::int64_t>(0, 15);
        }
        const auto target = *rc::gen::inRange<std::int64_t>(0, 60);
        const auto lin = *rc::gen::inRange<std::int64_t>(-20, 21);

        auto cost = [&](std::size_t j, std::size_t i) -> std::int64_t {
            const std::int64_t seg = pref[i] - pref[j];
            const std::int64_t diff = seg - target;
            return diff * diff + lin * seg;
        };

        const auto actual = monge_dp_1d(n, cost, std::int64_t{0});
        const auto expected = naive_dp_1d(n, cost, std::int64_t{0});
        RC_ASSERT(actual == expected);
    });
}

} // namespace

/**
 * @file smawk.hpp
 * @brief Linear-time SMAWK row-minima algorithm and Galil-Park 1D Monge dynamic programming.
 *
 * Implements:
 * - Iterative, in-place SMAWK (Aggarwal, Klawe, Moran, Shor, & Wilber 1987) computing leftmost
 *   row minima of an N x M totally monotone matrix in O(N + M) oracle evaluations (at most
 *   2.5(N + N) comparisons on square matrices) with zero dynamic heap allocations outside the
 *   returned output vector.
 * - Linear-time O(N) 1D concave/Monge dynamic programming (Galil & Park 1990) solving
 *   dp[i] = min_{0 <= j < i} (dp[j] + cost(j, i)).
 */

#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace algoat::dp {

/**
 * @brief Concept for matrix cost oracles callable as @c f(row, col) returning a value convertible
 * to @p T.
 *
 * @tparam F Oracle functor type.
 * @tparam T Expected convertible value type.
 */
template <typename F, typename T>
concept MongeMatrixOracle = requires(F& f, std::size_t r, std::size_t c) {
    { f(r, c) } -> std::convertible_to<T>;
};

namespace detail {

struct SmawkFrame {
    std::size_t col_start{0};
    std::size_t col_len{0};
    bool implicit_cols{true};
};

// Returns the leftmost minimizing column in the inclusive range [lo, hi] for `row`.
template <typename MatrixOracle>
[[nodiscard]] std::size_t argmin_range(std::size_t row, std::size_t lo, std::size_t hi,
                                       MatrixOracle& oracle) {
    if (lo >= hi) {
        return lo;
    }
    std::size_t best_col = lo;
    auto best_val = oracle(row, lo);
    for (std::size_t c = lo + 1; c <= hi; ++c) {
        auto val = oracle(row, c);
        if (val < best_val) {
            best_val = std::move(val);
            best_col = c;
        }
    }
    return best_col;
}

// Returns the leftmost minimizing column among `cols` (non-empty) for `row`.
template <typename MatrixOracle>
[[nodiscard]] std::size_t argmin_indirect(std::size_t row, std::span<const std::size_t> cols,
                                          MatrixOracle& oracle) {
    std::size_t best_col = cols[0];
    if (cols.size() == 1) {
        return best_col;
    }
    auto best_val = oracle(row, best_col);
    for (std::size_t k = 1; k < cols.size(); ++k) {
        const std::size_t col = cols[k];
        auto val = oracle(row, col);
        if (val < best_val) {
            best_val = std::move(val);
            best_col = col;
        }
    }
    return best_col;
}

// Executes one top-down SMAWK REDUCE phase into `output[ws_pos ..]` with AKMSW early-stop.
template <typename MatrixOracle>
SmawkFrame reduce_level(std::size_t n_d, std::size_t row_off, std::size_t stride,
                        SmawkFrame prev_frame, std::span<std::size_t> output, std::size_t& ws_pos,
                        MatrixOracle& oracle) {
    if (prev_frame.col_len <= n_d) {
        return prev_frame;
    }

    const std::size_t out_start = ws_pos;
    std::size_t stack_len = 0;

    for (std::size_t idx = 0; idx < prev_frame.col_len; ++idx) {
        const std::size_t remaining = prev_frame.col_len - idx;
        if (stack_len + remaining == n_d) {
            // AKMSW early-stop: exactly n_d candidate columns remain; copy directly.
            if (prev_frame.implicit_cols) {
                for (std::size_t c = idx; c < prev_frame.col_len; ++c) {
                    output[out_start + stack_len] = c;
                    ++stack_len;
                }
            } else {
                for (std::size_t k = idx; k < prev_frame.col_len; ++k) {
                    output[out_start + stack_len] = output[prev_frame.col_start + k];
                    ++stack_len;
                }
            }
            break;
        }

        const std::size_t col = prev_frame.implicit_cols ? idx : output[prev_frame.col_start + idx];
        while (stack_len > 0 && stack_len + remaining > n_d) {
            const std::size_t row = row_off + (stack_len - 1) * stride;
            if (oracle(row, col) < oracle(row, output[out_start + stack_len - 1])) {
                --stack_len;
            } else {
                break;
            }
        }
        if (stack_len < n_d) {
            output[out_start + stack_len] = col;
            ++stack_len;
        }
    }

    ws_pos += stack_len;
    return SmawkFrame{out_start, stack_len, false};
}

// Scatters child answers into odd slots and interpolates even rows for one SMAWK level.
template <typename MatrixOracle>
void interpolate_level(std::size_t n_d, std::size_t num_cols, std::size_t row_off,
                       std::size_t stride, SmawkFrame frame, std::span<std::size_t> output,
                       MatrixOracle& oracle) {
    const std::size_t num_rows = output.size();
    const std::size_t n_next = n_d >> 1;
    const std::size_t out_base = num_rows - n_d;
    const std::size_t prev_ans_base = num_rows - n_next;

    // Scatter ans_{d+1} left-to-right into odd slots of ans_d (destination <= source).
    for (std::size_t t = 0; t < n_next; ++t) {
        output[out_base + 2 * t + 1] = output[prev_ans_base + t];
    }

    if (frame.implicit_cols) {
        for (std::size_t i = 0; i < n_d; i += 2) {
            const std::size_t row = row_off + i * stride;
            const std::size_t lo = (i == 0) ? 0 : output[out_base + i - 1];
            const std::size_t hi = (i + 1 < n_d) ? output[out_base + i + 1] : (num_cols - 1);
            output[out_base + i] = argmin_range(row, lo, hi, oracle);
        }
        return;
    }

    const std::span<const std::size_t> cols = output.subspan(frame.col_start, frame.col_len);
    std::size_t start = 0;
    for (std::size_t i = 0; i < n_d; i += 2) {
        const std::size_t row = row_off + i * stride;
        std::size_t stop = start;
        if (i + 1 < n_d) {
            const std::size_t target = output[out_base + i + 1];
            while (stop + 1 < cols.size() && cols[stop] != target) {
                ++stop;
            }
        } else {
            stop = cols.size() - 1;
        }
        output[out_base + i] = argmin_indirect(row, cols.subspan(start, stop - start + 1), oracle);
        start = stop;
    }
}

// Iterative, zero-extra-allocation SMAWK core operating completely in-place inside `output`.
// Preconditions: `output.size() == num_rows`, and `num_cols > 0` when `num_rows > 0`.
template <typename MatrixOracle>
void smawk_into(std::size_t num_rows, std::size_t num_cols, MatrixOracle& oracle,
                std::span<std::size_t> output) {
    if (num_rows == 0) {
        return;
    }
    if (num_cols == 1) {
        std::fill_n(output.data(), num_rows, std::size_t{0});
        return;
    }
    if (num_rows == 1) {
        output[0] = argmin_range(0, 0, num_cols - 1, oracle);
        return;
    }

    // By the binary floor-halving identity, for all N >= 1 and d >= 1:
    //   sum_{j=1..d} floor(N / 2^j) + floor(N / 2^d) <= N.
    // Skipping level-0 REDUCE allows storing all reduced column stacks R_1..R_d contiguously
    // in prefix output[0 .. P_d - 1] while storing level-d answers in suffix
    // output[N - n_d .. N - 1] with strictly zero overlap and zero extra heap allocations.
    std::array<SmawkFrame, 64> frames{};
    frames[0] = SmawkFrame{0, num_cols, true};
    std::size_t ws_pos = 0;
    std::size_t depth = 1;

    // Phase 1: Top-down REDUCE for levels d = 1, 2, ... while n_d > 1.
    while ((num_rows >> depth) > 1) {
        const std::size_t n_d = num_rows >> depth;
        const std::size_t stride = std::size_t{1} << depth;
        frames[depth] =
            reduce_level(n_d, stride - 1, stride, frames[depth - 1], output, ws_pos, oracle);
        ++depth;
    }

    // Base case: depth L where n_L == 1. Single active row = (1 << L) - 1.
    const std::size_t base_row = (std::size_t{1} << depth) - 1;
    const SmawkFrame base_cols = frames[depth - 1];
    output[num_rows - 1] =
        base_cols.implicit_cols
            ? argmin_range(base_row, 0, num_cols - 1, oracle)
            : argmin_indirect(base_row, output.subspan(base_cols.col_start, base_cols.col_len),
                              oracle);

    // Phase 2: Bottom-up INTERPOLATE for levels d = depth - 1 down to 0.
    for (std::size_t d = depth; d-- > 0;) {
        const std::size_t n_d = num_rows >> d;
        const std::size_t stride = std::size_t{1} << d;
        interpolate_level(n_d, num_cols, stride - 1, stride, frames[d], output, oracle);
    }
}

} // namespace detail

/**
 * @brief Computes the leftmost minimum column index for each row of an @p num_rows x @p num_cols
 * totally monotone matrix in O(num_rows + num_cols) oracle evaluations.
 *
 * Performs zero dynamic heap allocations outside of the returned @c std::vector<std::size_t>.
 *
 * @tparam MatrixOracle Callable with signature @c (std::size_t, std::size_t) -> T where @c T
 * supports @c operator<.
 * @param num_rows Number of matrix rows.
 * @param num_cols Number of matrix columns (must be > 0 when @p num_rows > 0).
 * @param oracle Implicit matrix entry oracle.
 * @return Vector of length @p num_rows containing the leftmost minimizing column index per row.
 * @throws std::invalid_argument If @p num_rows > 0 and @p num_cols == 0.
 */
template <typename MatrixOracle>
    requires std::invocable<MatrixOracle&, std::size_t, std::size_t> &&
             requires(MatrixOracle& oracle, std::size_t r, std::size_t c) {
                 { oracle(r, c) < oracle(r, c) } -> std::convertible_to<bool>;
             }
[[nodiscard]] std::vector<std::size_t> smawk(std::size_t num_rows, std::size_t num_cols,
                                             MatrixOracle&& oracle) {
    if (num_rows == 0) {
        return {};
    }
    if (num_cols == 0) {
        throw std::invalid_argument("smawk: num_cols must be > 0 when num_rows > 0");
    }

    std::vector<std::size_t> output(num_rows);
    detail::smawk_into(num_rows, num_cols, oracle, std::span<std::size_t>{output});
    return output;
}

/**
 * @brief Linear-time O(n) 1D concave/Monge dynamic programming optimizer via Galil-Park (1990).
 *
 * Computes the DP table @c dp[0..n-1] satisfying:
 * @code
 *   dp[0] = base_case
 *   dp[i] = min_{0 <= j < i} { dp[j] + cost(j, i) }   for 1 <= i < n
 * @endcode
 * whenever @p cost satisfies the Monge property (concave quadrangle inequality):
 * @c cost(a, c) + cost(b, d) <= cost(a, d) + cost(b, c) for all @c a < b < c < d.
 *
 * Uses an inline stack buffer for @c n <= 2049 (zero heap allocations outside @c dp) and a single
 * reusable workspace buffer of length @c n / 2 for larger inputs.
 *
 * @note @p ValueType defaults to @c double; pass an explicit @p base_case (e.g. @c std::int64_t{0})
 * when evaluating exact 64-bit integer cost functions to avoid floating-point rounding above 2^53.
 *
 * @tparam CostFn Callable with signature @c (std::size_t j, std::size_t i) -> ValueType invoked
 * strictly with @c 0 <= j < i < n.
 * @tparam ValueType Numeric/ordered DP value type (defaults to @c double).
 * @param n Number of DP states to compute (returned vector has length @p n).
 * @param cost Transition cost oracle @c cost(j, i) satisfying the Monge property.
 * @param base_case Initial state value @c dp[0] (defaults to @c ValueType{0}).
 * @return Vector @c dp of length @p n containing optimal DP values.
 */
template <typename CostFn, typename ValueType = double>
    requires MongeMatrixOracle<CostFn, ValueType> && requires(ValueType a, ValueType b) {
        { a + b } -> std::convertible_to<ValueType>;
        { a < b } -> std::convertible_to<bool>;
    }
[[nodiscard]] std::vector<ValueType> monge_dp_1d(std::size_t n, CostFn&& cost,
                                                 ValueType base_case = ValueType{0}) {
    if (n == 0) {
        return {};
    }

    std::vector<ValueType> dp(n, base_case);
    if (n == 1) {
        return dp;
    }

    constexpr std::size_t kInlineWorkspaceCap = 1024;
    const std::size_t max_block_rows = n / 2;
    std::array<std::size_t, kInlineWorkspaceCap> stack_workspace{};
    std::vector<std::size_t> heap_workspace;
    std::span<std::size_t> workspace;
    if (max_block_rows <= kInlineWorkspaceCap) {
        workspace = std::span<std::size_t>{stack_workspace.data(), max_block_rows};
    } else {
        heap_workspace.resize(max_block_rows);
        workspace = std::span<std::size_t>{heap_workspace};
    }

    auto eval_transition = [&](std::size_t src, std::size_t dst) -> ValueType {
        return static_cast<ValueType>(dp[src] + static_cast<ValueType>(cost(src, dst)));
    };

    std::size_t finished = 0;
    std::size_t base = 0;
    std::size_t tentative = 0;
    std::size_t initialized_up_to = 0;

    while (finished + 1 < n) {
        const std::size_t i = finished + 1;
        if (i > tentative) {
            // Overflow-free equivalent of min(2 * finished - base + 1, n - 1).
            const std::size_t span_ext = std::min(finished - base, (n - 1) - i);
            tentative = i + span_ext;

            const std::size_t block_rows = tentative - finished;
            const std::size_t block_cols = finished - base + 1;
            const std::span<std::size_t> smawk_out = workspace.first(block_rows);

            auto block_oracle = [&](std::size_t local_row, std::size_t local_col) -> ValueType {
                return eval_transition(base + local_col, i + local_row);
            };
            detail::smawk_into(block_rows, block_cols, block_oracle, smawk_out);

            for (std::size_t lr = 0; lr < block_rows; ++lr) {
                const std::size_t dst = i + lr;
                const ValueType cand = eval_transition(base + smawk_out[lr], dst);
                if (dst > initialized_up_to || cand < dp[dst]) {
                    dp[dst] = cand;
                }
            }
            if (tentative > initialized_up_to) {
                initialized_up_to = tentative;
            }
        }

        // dp[i] is now finalized over all predecessors [0 .. i - 1].
        finished = i;

        if (finished < tentative) {
            const ValueType cand = eval_transition(finished, tentative);
            if (cand < dp[tentative]) {
                // Source `finished` strictly beats all predecessors < finished at `tentative`,
                // hence at all destinations >= tentative by the Monge property.
                base = finished;
                tentative = finished;
            }
        }
    }

    return dp;
}

} // namespace algoat::dp

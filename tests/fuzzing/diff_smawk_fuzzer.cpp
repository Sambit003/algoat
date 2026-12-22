#include "algoat/dp/smawk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using algoat::dp::monge_dp_1d;
using algoat::dp::smawk;

struct ByteCursor {
    const std::uint8_t* data;
    std::size_t size;
    std::size_t pos{0};

    std::uint8_t next_u8() {
        if (pos >= size) {
            return 0;
        }
        return data[pos++];
    }

    std::int64_t next_i8() {
        return static_cast<std::int64_t>(static_cast<std::int8_t>(next_u8()));
    }
};

std::vector<std::int64_t> build_monge_flat(std::size_t rows, std::size_t cols, ByteCursor& cur,
                                           bool sparse_ties) {
    std::vector<std::int64_t> u(rows, 0);
    std::vector<std::int64_t> v(cols, 0);
    for (std::size_t i = 0; i < rows; ++i) {
        u[i] = cur.next_i8();
    }
    for (std::size_t j = 0; j < cols; ++j) {
        v[j] = cur.next_i8();
    }

    std::vector<std::int64_t> pref(rows * cols, 0);
    for (std::size_t i = 1; i < rows; ++i) {
        for (std::size_t j = 1; j < cols; ++j) {
            const std::uint8_t b = cur.next_u8();
            const std::int64_t d = sparse_ties ? static_cast<std::int64_t>(b & 1U)
                                               : static_cast<std::int64_t>(b % 17U);
            pref[i * cols + j] = d + pref[(i - 1) * cols + j] + pref[i * cols + (j - 1)] -
                                 pref[(i - 1) * cols + (j - 1)];
        }
    }

    std::vector<std::int64_t> mat(rows * cols, 0);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            mat[i * cols + j] = u[i] + v[j] - pref[i * cols + j];
        }
    }
    return mat;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 3) {
        return 0;
    }

    ByteCursor cur{data, size, 0};
    const std::uint8_t mode = cur.next_u8();
    const std::size_t rows = static_cast<std::size_t>(cur.next_u8() % 64U);
    const std::size_t cols = 1U + static_cast<std::size_t>(cur.next_u8() % 64U);

    if ((mode & 3U) == 0U || (mode & 3U) == 1U) {
        // Mode 0/1: Differential test of smawk on canonical Monge matrices vs brute-force O(NM)
        const bool sparse_ties = (mode & 1U) != 0U;
        if (rows == 0) {
            const auto res = smawk(0, cols, [](std::size_t, std::size_t) -> int { return 0; });
            if (!res.empty()) {
                __builtin_trap();
            }
            return 0;
        }

        const auto mat = build_monge_flat(rows, cols, cur, sparse_ties);
        const auto actual =
            smawk(rows, cols, [&](std::size_t r, std::size_t c) { return mat[r * cols + c]; });
        if (actual.size() != rows) {
            __builtin_trap();
        }
        for (std::size_t r = 0; r < rows; ++r) {
            std::size_t best_c = 0;
            std::int64_t best_v = mat[r * cols];
            for (std::size_t c = 1; c < cols; ++c) {
                const std::int64_t v = mat[r * cols + c];
                if (v < best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            if (actual[r] != best_c) {
                __builtin_trap();
            }
        }
    } else if ((mode & 3U) == 2U) {
        // Mode 2: Differential test of monge_dp_1d vs brute-force O(N^2) DP
        const std::size_t n = rows;
        const std::int64_t base_case = cur.next_i8();
        if (n == 0) {
            const auto res = monge_dp_1d(
                0, [](std::size_t, std::size_t) -> std::int64_t { return 0; }, base_case);
            if (!res.empty()) {
                __builtin_trap();
            }
            return 0;
        }

        const auto mat = build_monge_flat(n, n, cur, (mode & 4U) != 0U);
        const auto actual = monge_dp_1d(
            n,
            [&](std::size_t j, std::size_t i) -> std::int64_t {
                if (j >= i || i >= n) {
                    __builtin_trap();
                }
                return mat[j * n + i];
            },
            base_case);

        if (actual.size() != n) {
            __builtin_trap();
        }
        std::vector<std::int64_t> expected(n, base_case);
        for (std::size_t i = 1; i < n; ++i) {
            std::int64_t best = expected[0] + mat[i];
            for (std::size_t j = 1; j < i; ++j) {
                const std::int64_t cand = expected[j] + mat[j * n + i];
                if (cand < best) {
                    best = cand;
                }
            }
            expected[i] = best;
        }
        if (actual != expected) {
            __builtin_trap();
        }
    } else {
        // Mode 3: Arbitrary non-Monge matrix — must remain UB-free and return in-bounds indices
        if (rows == 0) {
            return 0;
        }
        std::vector<std::int64_t> mat(rows * cols, 0);
        for (auto& x : mat) {
            x = cur.next_i8();
        }
        const auto actual =
            smawk(rows, cols, [&](std::size_t r, std::size_t c) { return mat[r * cols + c]; });
        if (actual.size() != rows) {
            __builtin_trap();
        }
        for (std::size_t col : actual) {
            if (col >= cols) {
                __builtin_trap();
            }
        }
    }

    return 0;
}

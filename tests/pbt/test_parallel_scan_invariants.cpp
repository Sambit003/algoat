#include "algoat/parallel/parallel_scan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <iterator>
#include <numeric>
#include <rapidcheck.h>
#include <vector>

namespace {

using algoat::parallel::parallel_filter;
using algoat::parallel::parallel_scan;
using algoat::parallel::parallel_scan_copy;
using algoat::parallel::ScanType;

struct Mat2x2 {
    static constexpr std::int64_t kMod = 1000003LL;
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

TEST(ParallelScanPBT, InclusiveAndExclusiveMatchStdScan) {
    rc::check("parallel_scan matches std::inclusive_scan and std::exclusive_scan",
              [](std::vector<std::int64_t> values, std::int64_t init_raw) {
                  const std::int64_t init = init_raw % 10000LL;
                  for (auto& v : values) {
                      v %= 10000LL;
                  }

                  auto inc = values;
                  std::vector<std::int64_t> inc_oracle(values.size());
                  std::inclusive_scan(values.begin(), values.end(), inc_oracle.begin(),
                                      std::plus<>{}, init);
                  parallel_scan(inc.begin(), inc.end(), std::plus<>{}, init, ScanType::Inclusive);
                  RC_ASSERT(inc == inc_oracle);

                  auto exc = values;
                  std::vector<std::int64_t> exc_oracle(values.size());
                  std::exclusive_scan(values.begin(), values.end(), exc_oracle.begin(), init,
                                      std::plus<>{});
                  parallel_scan(exc.begin(), exc.end(), std::plus<>{}, init, ScanType::Exclusive);
                  RC_ASSERT(exc == exc_oracle);

                  std::vector<std::int64_t> copy_out(values.size());
                  auto end_it = parallel_scan_copy(values.begin(), values.end(), copy_out.begin(),
                                                   std::plus<>{}, init, ScanType::Exclusive);
                  RC_ASSERT(end_it == copy_out.end());
                  RC_ASSERT(copy_out == exc_oracle);
              });
}

TEST(ParallelScanPBT, LargeParallelThresholdAndNonCommutativeMonoid) {
    rc::check("parallel_scan matches std scan above parallel threshold for non-commutative Mat2x2",
              [](std::uint16_t extra, std::uint32_t seed) {
                  const std::size_t n = 32768U + static_cast<std::size_t>(extra % 4096U);
                  std::vector<Mat2x2> mats(n);
                  std::uint32_t state = seed ^ 0x9E3779B9U;
                  auto next_val = [&state]() -> std::int64_t {
                      state ^= state << 13U;
                      state ^= state >> 17U;
                      state ^= state << 5U;
                      return static_cast<std::int64_t>(state % 17U);
                  };
                  for (std::size_t i = 0U; i < n; ++i) {
                      mats[i] = Mat2x2{next_val(), next_val(), next_val(), next_val()};
                  }

                  const Mat2x2 id{};
                  const Mat2x2Mul mul{};

                  auto actual = mats;
                  std::vector<Mat2x2> oracle(n);
                  std::exclusive_scan(mats.begin(), mats.end(), oracle.begin(), id, mul);
                  parallel_scan(actual.begin(), actual.end(), mul, id, ScanType::Exclusive);
                  RC_ASSERT(actual == oracle);
              });
}

TEST(ParallelScanPBT, ParallelFilterMatchesStdCopyIf) {
    rc::check("parallel_filter preserves order and matches std::copy_if",
              [](std::vector<std::int32_t> values, std::uint8_t mod_raw) {
                  const std::int32_t mod = static_cast<std::int32_t>((mod_raw % 7U) + 1U);
                  auto pred = [mod](std::int32_t x) { return (x % mod) == 0; };

                  auto actual = parallel_filter(std::span<const std::int32_t>{values}, pred);
                  std::vector<std::int32_t> expected;
                  std::copy_if(values.begin(), values.end(), std::back_inserter(expected), pred);
                  RC_ASSERT(actual == expected);
              });
}

} // namespace

#include "algoat/parallel/work_stealing_deque.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <string>
#include <utility>
#include <vector>

namespace {

using algoat::parallel::WorkStealingDeque;

TEST(WorkStealingDequePBT, InlineAtomicTierMatchesStdDequeOracle) {
    rc::check("WorkStealingDeque<int64_t> push_bottom/pop_bottom/steal_top match std::deque",
              [](std::uint8_t pow_raw, std::vector<std::pair<std::uint8_t, std::int64_t>> ops) {
                  const std::size_t init_cap = std::size_t{1} << (pow_raw % 5U); // 1..16
                  WorkStealingDeque<std::int64_t> dq(init_cap);
                  std::deque<std::int64_t> oracle;

                  for (const auto& [op_raw, val] : ops) {
                      const std::uint8_t op = op_raw % 3U;
                      if (op == 0U) {
                          dq.push_bottom(val);
                          oracle.push_back(val);
                      } else if (op == 1U) {
                          const auto res = dq.pop_bottom();
                          if (!oracle.empty()) {
                              RC_ASSERT(res.has_value());
                              RC_ASSERT(*res == oracle.back());
                              oracle.pop_back();
                          } else {
                              RC_ASSERT(!res.has_value());
                          }
                      } else {
                          const auto res = dq.steal_top();
                          if (!oracle.empty()) {
                              RC_ASSERT(res.has_value());
                              RC_ASSERT(*res == oracle.front());
                              oracle.pop_front();
                          } else {
                              RC_ASSERT(!res.has_value());
                          }
                      }

                      RC_ASSERT(dq.size() == oracle.size());
                      RC_ASSERT(dq.empty() == oracle.empty());
                      RC_ASSERT(dq.capacity() >= dq.size());
                  }
              });
}

TEST(WorkStealingDequePBT, BoxedRecycledTierMatchesStdDequeOracle) {
    rc::check("WorkStealingDeque<std::string> recycled node pool matches std::deque",
              [](std::vector<std::pair<std::uint8_t, std::string>> ops) {
                  WorkStealingDeque<std::string> dq(2);
                  std::deque<std::string> oracle;

                  for (const auto& [op_raw, val] : ops) {
                      const std::uint8_t op = op_raw % 3U;
                      if (op == 0U) {
                          dq.push_bottom(val);
                          oracle.push_back(val);
                      } else if (op == 1U) {
                          const auto res = dq.pop_bottom();
                          if (!oracle.empty()) {
                              RC_ASSERT(res.has_value());
                              RC_ASSERT(*res == oracle.back());
                              oracle.pop_back();
                          } else {
                              RC_ASSERT(!res.has_value());
                          }
                      } else {
                          const auto res = dq.steal_top();
                          if (!oracle.empty()) {
                              RC_ASSERT(res.has_value());
                              RC_ASSERT(*res == oracle.front());
                              oracle.pop_front();
                          } else {
                              RC_ASSERT(!res.has_value());
                          }
                      }

                      RC_ASSERT(dq.size() == oracle.size());
                      RC_ASSERT(dq.empty() == oracle.empty());
                  }
              });
}

} // namespace

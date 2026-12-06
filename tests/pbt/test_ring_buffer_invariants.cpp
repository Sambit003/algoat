#include "algoat/parallel/ring_buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <span>
#include <vector>

namespace {

using algoat::parallel::MPMCQueue;
using algoat::parallel::SPSCQueue;

TEST(RingBufferPBT, SPSCMatchesBoundedDequeModel) {
    rc::check("SPSCQueue single-item and bulk ops match a bounded std::deque oracle",
              [](std::vector<std::pair<std::uint8_t, std::int32_t>> ops) {
                  constexpr std::size_t kCap = 16;
                  SPSCQueue<std::int32_t, kCap> q;
                  std::deque<std::int32_t> oracle;

                  for (const auto& [op_raw, val] : ops) {
                      const std::uint8_t op = op_raw % 4U;
                      if (op == 0U) {
                          const bool ok = q.try_push(val);
                          if (oracle.size() < kCap) {
                              RC_ASSERT(ok);
                              oracle.push_back(val);
                          } else {
                              RC_ASSERT(!ok);
                          }
                      } else if (op == 1U) {
                          std::int32_t out = 0;
                          const bool ok = q.try_pop(out);
                          if (!oracle.empty()) {
                              RC_ASSERT(ok);
                              RC_ASSERT(out == oracle.front());
                              oracle.pop_front();
                          } else {
                              RC_ASSERT(!ok);
                          }
                      } else if (op == 2U) {
                          const std::size_t n = (static_cast<std::size_t>(op_raw) % 8U) + 1U;
                          std::vector<std::int32_t> batch(n);
                          for (std::size_t i = 0; i < n; ++i) {
                              batch[i] = val + static_cast<std::int32_t>(i);
                          }
                          const std::size_t expected = std::min(n, kCap - oracle.size());
                          const std::size_t pushed =
                              q.push_bulk(std::span<const std::int32_t>{batch});
                          RC_ASSERT(pushed == expected);
                          for (std::size_t i = 0; i < pushed; ++i) {
                              oracle.push_back(batch[i]);
                          }
                      } else {
                          const std::size_t n = (static_cast<std::size_t>(op_raw) % 8U) + 1U;
                          std::vector<std::int32_t> out(n);
                          const std::size_t expected = std::min(n, oracle.size());
                          const std::size_t popped = q.pop_bulk(std::span<std::int32_t>{out});
                          RC_ASSERT(popped == expected);
                          for (std::size_t i = 0; i < popped; ++i) {
                              RC_ASSERT(out[i] == oracle.front());
                              oracle.pop_front();
                          }
                      }

                      RC_ASSERT(q.size() == oracle.size());
                      RC_ASSERT(q.empty() == oracle.empty());
                  }
              });
}

TEST(RingBufferPBT, MPMCMatchesBoundedDequeModel) {
    rc::check("MPMCQueue single-threaded op traces match a bounded std::deque oracle",
              [](std::uint8_t pow_raw, std::vector<std::pair<bool, std::int64_t>> ops) {
                  const std::size_t cap = std::size_t{1} << ((pow_raw % 6U) + 1U); // 2..64
                  MPMCQueue<std::int64_t> q(cap);
                  std::deque<std::int64_t> oracle;

                  RC_ASSERT(q.capacity() == cap);

                  for (const auto& [is_push, val] : ops) {
                      if (is_push) {
                          const bool ok = q.try_push(val);
                          if (oracle.size() < cap) {
                              RC_ASSERT(ok);
                              oracle.push_back(val);
                          } else {
                              RC_ASSERT(!ok);
                          }
                      } else {
                          std::int64_t out = 0;
                          const bool ok = q.try_pop(out);
                          if (!oracle.empty()) {
                              RC_ASSERT(ok);
                              RC_ASSERT(out == oracle.front());
                              oracle.pop_front();
                          } else {
                              RC_ASSERT(!ok);
                          }
                      }

                      RC_ASSERT(q.size() == oracle.size());
                      RC_ASSERT(q.empty() == oracle.empty());
                  }
              });
}

} // namespace

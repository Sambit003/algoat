#include "algoat/parallel/ring_buffer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 2U) {
        return 0;
    }

    // 1. Differential fuzz SPSCQueue<std::uint16_t, 16> against std::deque
    {
        constexpr std::size_t kCap = 16;
        algoat::parallel::SPSCQueue<std::uint16_t, kCap> q;
        std::deque<std::uint16_t> oracle;

        for (std::size_t i = 0; i + 1U < size; i += 2U) {
            const std::uint8_t op = data[i] % 4U;
            const std::uint16_t val = static_cast<std::uint16_t>(
                (static_cast<std::uint16_t>(data[i]) << 8U) | data[i + 1U]);

            if (op == 0U) {
                const bool ok = q.try_push(val);
                if (oracle.size() < kCap) {
                    if (!ok) {
                        __builtin_trap();
                    }
                    oracle.push_back(val);
                } else if (ok) {
                    __builtin_trap();
                }
            } else if (op == 1U) {
                std::uint16_t out = 0;
                const bool ok = q.try_pop(out);
                if (!oracle.empty()) {
                    if (!ok || out != oracle.front()) {
                        __builtin_trap();
                    }
                    oracle.pop_front();
                } else if (ok) {
                    __builtin_trap();
                }
            } else if (op == 2U) {
                const std::size_t n = (data[i + 1U] % 8U) + 1U;
                std::vector<std::uint16_t> batch(n);
                for (std::size_t k = 0; k < n; ++k) {
                    batch[k] = static_cast<std::uint16_t>(val + k);
                }
                const std::size_t expected = std::min(n, kCap - oracle.size());
                const std::size_t pushed = q.push_bulk(std::span<const std::uint16_t>{batch});
                if (pushed != expected) {
                    __builtin_trap();
                }
                for (std::size_t k = 0; k < pushed; ++k) {
                    oracle.push_back(batch[k]);
                }
            } else {
                const std::size_t n = (data[i + 1U] % 8U) + 1U;
                std::vector<std::uint16_t> out(n);
                const std::size_t expected = std::min(n, oracle.size());
                const std::size_t popped = q.pop_bulk(std::span<std::uint16_t>{out});
                if (popped != expected) {
                    __builtin_trap();
                }
                for (std::size_t k = 0; k < popped; ++k) {
                    if (out[k] != oracle.front()) {
                        __builtin_trap();
                    }
                    oracle.pop_front();
                }
            }

            if (q.size() != oracle.size() || q.empty() != oracle.empty()) {
                __builtin_trap();
            }
        }
    }

    // 2. Differential fuzz MPMCQueue<std::uint16_t> against std::deque
    {
        const std::size_t cap = std::size_t{1} << ((data[0] % 6U) + 1U); // 2..64
        algoat::parallel::MPMCQueue<std::uint16_t> q(cap);
        std::deque<std::uint16_t> oracle;

        for (std::size_t i = 1; i + 1U < size; i += 2U) {
            const bool is_push = (data[i] & 1U) == 0U;
            const std::uint16_t val = static_cast<std::uint16_t>(
                (static_cast<std::uint16_t>(data[i]) << 8U) | data[i + 1U]);

            if (is_push) {
                const bool ok = q.try_push(val);
                if (oracle.size() < cap) {
                    if (!ok) {
                        __builtin_trap();
                    }
                    oracle.push_back(val);
                } else if (ok) {
                    __builtin_trap();
                }
            } else {
                std::uint16_t out = 0;
                const bool ok = q.try_pop(out);
                if (!oracle.empty()) {
                    if (!ok || out != oracle.front()) {
                        __builtin_trap();
                    }
                    oracle.pop_front();
                } else if (ok) {
                    __builtin_trap();
                }
            }

            if (q.size() != oracle.size() || q.empty() != oracle.empty()) {
                __builtin_trap();
            }
        }
    }

    return 0;
}

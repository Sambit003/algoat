#include "algoat/parallel/work_stealing_deque.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 2U) {
        return 0;
    }

    const std::size_t init_cap = std::size_t{1} << (data[0] % 5U); // 1..16

    // 1. Differential fuzz Tier-1 inline lock-free WorkStealingDeque<std::uint32_t>
    {
        algoat::parallel::WorkStealingDeque<std::uint32_t> dq(init_cap);
        std::deque<std::uint32_t> oracle;

        for (std::size_t i = 1U; i + 1U < size; i += 2U) {
            const std::uint8_t op = data[i] % 3U;
            const std::uint32_t val =
                (static_cast<std::uint32_t>(data[i]) << 8U) | data[i + 1U];

            if (op == 0U) {
                dq.push_bottom(val);
                oracle.push_back(val);
            } else if (op == 1U) {
                const auto res = dq.pop_bottom();
                if (!oracle.empty()) {
                    if (!res.has_value() || *res != oracle.back()) {
                        __builtin_trap();
                    }
                    oracle.pop_back();
                } else if (res.has_value()) {
                    __builtin_trap();
                }
            } else {
                const auto res = dq.steal_top();
                if (!oracle.empty()) {
                    if (!res.has_value() || *res != oracle.front()) {
                        __builtin_trap();
                    }
                    oracle.pop_front();
                } else if (res.has_value()) {
                    __builtin_trap();
                }
            }

            if (dq.size() != oracle.size() || dq.empty() != oracle.empty()) {
                __builtin_trap();
            }
        }
    }

    // 2. Differential fuzz Tier-2 recycled boxed WorkStealingDeque<std::string>
    {
        algoat::parallel::WorkStealingDeque<std::string> dq(init_cap);
        std::deque<std::string> oracle;

        for (std::size_t i = 1U; i + 1U < size; i += 2U) {
            const std::uint8_t op = data[i] % 3U;
            std::string payload(static_cast<std::size_t>((data[i + 1U] % 24U) + 1U),
                                static_cast<char>('a' + (data[i] % 26U)));

            if (op == 0U) {
                dq.push_bottom(payload);
                oracle.push_back(payload);
            } else if (op == 1U) {
                const auto res = dq.pop_bottom();
                if (!oracle.empty()) {
                    if (!res.has_value() || *res != oracle.back()) {
                        __builtin_trap();
                    }
                    oracle.pop_back();
                } else if (res.has_value()) {
                    __builtin_trap();
                }
            } else {
                const auto res = dq.steal_top();
                if (!oracle.empty()) {
                    if (!res.has_value() || *res != oracle.front()) {
                        __builtin_trap();
                    }
                    oracle.pop_front();
                } else if (res.has_value()) {
                    __builtin_trap();
                }
            }

            if (dq.size() != oracle.size() || dq.empty() != oracle.empty()) {
                __builtin_trap();
            }
        }
    }

    return 0;
}

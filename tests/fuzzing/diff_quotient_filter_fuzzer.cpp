#include "algoat/sketches/quotient_filter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

using namespace algoat::sketches;

namespace {

template <std::size_t RemainderBits>
void fuzz_quotient_filter(const std::uint8_t* data, std::size_t size, std::size_t init_q) {
    QuotientFilter<std::uint64_t, RemainderBits> qf(init_q);
    QuotientFilter<std::uint64_t, RemainderBits> qf_aux(init_q);
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::unordered_map<std::uint64_t, std::uint64_t> oracle_aux;

    std::size_t offset = 0;
    while (offset + 2 <= size) {
        const std::uint8_t op = data[offset++];
        const std::uint64_t key = data[offset++] & 0x3FU; // 64-key domain to stress collisions

        switch (op % 7U) {
        case 0:
        case 1: {
            if (qf.insert(key)) {
                ++oracle[key];
            }
            break;
        }
        case 2: {
            if (qf_aux.insert(key)) {
                ++oracle_aux[key];
            }
            break;
        }
        case 3: {
            auto it = oracle.find(key);
            if (it != oracle.end()) {
                if (!qf.remove(key)) {
                    __builtin_trap();
                }
                if (--(it->second) == 0ULL) {
                    oracle.erase(it);
                }
            }
            break;
        }
        case 4: {
            if (qf.remainder_bits() > 2U && qf.quotient_bits() < 10U) {
                qf.resize(qf.quotient_bits() + 1U);
                qf_aux.resize(qf_aux.quotient_bits() + 1U);
            }
            break;
        }
        case 5: {
            if (qf.quotient_bits() == qf_aux.quotient_bits() &&
                qf.remainder_bits() == qf_aux.remainder_bits() &&
                qf.occupied_slots() + qf_aux.occupied_slots() <= qf.capacity()) {
                qf.merge(qf_aux);
                for (const auto& [k, c] : oracle_aux) {
                    oracle[k] += c;
                }
                qf_aux.clear();
                oracle_aux.clear();
            }
            break;
        }
        default: {
            // Query check
            auto it = oracle.find(key);
            if (it != oracle.end()) {
                if (!qf.contains(key) || qf.count(key) < it->second) {
                    __builtin_trap();
                }
            }
            break;
        }
        }
    }

    // Final exhaustive oracle verification
    std::size_t expected_slots = 0;
    for (const auto& [k, c] : oracle) {
        expected_slots += static_cast<std::size_t>(c);
        if (!qf.contains(k) || qf.count(k) < c) {
            __builtin_trap();
        }
    }
    if (qf.occupied_slots() != expected_slots) {
        __builtin_trap();
    }
}

template <std::size_t RemainderBits>
void fuzz_counting_quotient_filter(const std::uint8_t* data, std::size_t size, std::size_t init_q) {
    CountingQuotientFilter<std::uint64_t, RemainderBits> cqf(init_q);
    CountingQuotientFilter<std::uint64_t, RemainderBits> cqf_aux(init_q);
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::unordered_map<std::uint64_t, std::uint64_t> oracle_aux;

    std::size_t offset = 0;
    while (offset + 3 <= size) {
        const std::uint8_t op = data[offset++];
        const std::uint64_t key = data[offset++] & 0x3FU;
        const std::uint8_t mag = data[offset++];
        const std::uint64_t cnt = (mag < 128) ? (static_cast<std::uint64_t>(mag & 0x0FU) + 1ULL)
                                              : (static_cast<std::uint64_t>(mag) * 17ULL);

        switch (op % 7U) {
        case 0:
        case 1: {
            if (cqf.insert(key, cnt)) {
                oracle[key] += cnt;
            }
            break;
        }
        case 2: {
            if (cqf_aux.insert(key, cnt)) {
                oracle_aux[key] += cnt;
            }
            break;
        }
        case 3: {
            auto it = oracle.find(key);
            if (it != oracle.end()) {
                const std::uint64_t dec = std::min(cnt, it->second);
                if (!cqf.remove(key, dec)) {
                    __builtin_trap();
                }
                it->second -= dec;
                if (it->second == 0ULL) {
                    oracle.erase(it);
                }
            }
            break;
        }
        case 4: {
            if (cqf.remainder_bits() > 3U && cqf.quotient_bits() < 10U) {
                cqf.resize(cqf.quotient_bits() + 1U);
                cqf_aux.resize(cqf_aux.quotient_bits() + 1U);
            }
            break;
        }
        case 5: {
            if (cqf.quotient_bits() == cqf_aux.quotient_bits() &&
                cqf.remainder_bits() == cqf_aux.remainder_bits() &&
                cqf.occupied_slots() + cqf_aux.occupied_slots() <= cqf.capacity()) {
                cqf.merge(cqf_aux);
                for (const auto& [k, c] : oracle_aux) {
                    oracle[k] += c;
                }
                cqf_aux.clear();
                oracle_aux.clear();
            }
            break;
        }
        default: {
            auto it = oracle.find(key);
            if (it != oracle.end()) {
                if (!cqf.contains(key) || cqf.count(key) < it->second) {
                    __builtin_trap();
                }
            }
            break;
        }
        }
    }

    std::uint64_t expected_total = 0ULL;
    for (const auto& [k, c] : oracle) {
        expected_total += c;
        if (!cqf.contains(k) || cqf.count(k) < c) {
            __builtin_trap();
        }
    }
    if (cqf.total_count() != expected_total) {
        __builtin_trap();
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 4) {
        return 0;
    }

    // Limit per-input ops so fuzzer throughput stays high while exploring deep sequences
    const std::size_t bounded_size = std::min<std::size_t>(size, 512U);
    const std::size_t q_small = 4U + (data[0] & 0x03U); // q in [4, 7]

    fuzz_quotient_filter<8>(data + 1, bounded_size - 1, q_small);
    fuzz_quotient_filter<12>(data + 1, bounded_size - 1, q_small);
    fuzz_counting_quotient_filter<4>(data + 1, bounded_size - 1,
                                     std::max<std::size_t>(5U, q_small));
    fuzz_counting_quotient_filter<8>(data + 1, bounded_size - 1,
                                     std::max<std::size_t>(5U, q_small));

    return 0;
}

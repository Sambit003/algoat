#include "algoat/sketches/heavy_keeper.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace algoat::sketches;

namespace {

template <typename HK> void verify_top_k_invariants(const HK& hk, std::size_t expected_bytes) {
    if (hk.size_in_bytes() != expected_bytes) {
        __builtin_trap();
    }
    const auto top = hk.top_k();
    if (top.size() > hk.capacity_k()) {
        __builtin_trap();
    }
    std::unordered_set<uint64_t> seen;
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (top[i].estimated_frequency == 0ULL) {
            __builtin_trap();
        }
        if (!seen.insert(top[i].key).second) {
            __builtin_trap();
        }
        if (hk.estimate(top[i].key) != top[i].estimated_frequency) {
            __builtin_trap();
        }
        if (i > 0) {
            if (top[i - 1].estimated_frequency < top[i].estimated_frequency) {
                __builtin_trap();
            }
            if (top[i - 1].estimated_frequency == top[i].estimated_frequency &&
                !(top[i - 1].key < top[i].key)) {
                __builtin_trap();
            }
        }
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size < 4) {
        return 0;
    }

    // Exercise default decay, custom small decay (two-level LUT), non-pow2 width, and K == 0
    HeavyKeeper<uint64_t, 16, 4, 64> hk_pow2(1.08, 0x11112222ULL);
    HeavyKeeper<uint64_t, 12, 3, 50> hk_custom(1.005, 0x33334444ULL);
    HeavyKeeper<uint64_t, 0, 4, 32> hk_zero_k(1.08, 0x55556666ULL);
    // Exact-tracking oracle sketch for small domain (<= 16 keys) on wide table
    HeavyKeeper<uint64_t, 16, 4, 2048> hk_exact(1.08, 0x77778888ULL);

    const std::size_t bytes_pow2 = hk_pow2.size_in_bytes();
    const std::size_t bytes_custom = hk_custom.size_in_bytes();
    const std::size_t bytes_zero_k = hk_zero_k.size_in_bytes();
    const std::size_t bytes_exact = hk_exact.size_in_bytes();

    std::unordered_map<uint64_t, uint64_t> exact_oracle;

    std::size_t offset = 0;
    while (offset + 4 <= size) {
        const uint8_t op = data[offset] & 0x07U;
        const uint8_t key_byte = data[offset + 1];
        uint16_t raw_count = 0;
        std::memcpy(&raw_count, data + offset + 2, sizeof(uint16_t));
        offset += 4;

        const uint64_t key = static_cast<uint64_t>(key_byte);
        const uint64_t small_key = static_cast<uint64_t>(key_byte & 0x0FU);

        switch (op) {
        case 0:
        case 1:
        case 2: {
            // Single-unit stream update (most frequent path)
            hk_pow2.update(key, 1ULL);
            hk_custom.update(key, 1ULL);
            hk_zero_k.update(key, 1ULL);
            hk_exact.update(small_key, 1ULL);
            exact_oracle[small_key] += 1ULL;
            break;
        }
        case 3:
        case 4: {
            // Batch update (exercises both small-loop <= 16 and Geometric skipping > 16)
            const uint64_t count = static_cast<uint64_t>(raw_count);
            hk_pow2.update(key, count);
            hk_custom.update(key, count);
            hk_zero_k.update(key, count);
            if (count > 0ULL) {
                hk_exact.update(small_key, count);
                exact_oracle[small_key] += count;
            }
            break;
        }
        case 5: {
            // Extreme count saturation check (UINT64_MAX / huge count)
            const uint64_t huge =
                ((raw_count & 1U) != 0U) ? std::numeric_limits<uint64_t>::max() : (1ULL << 40);
            hk_pow2.update(key, huge);
            hk_custom.update(key, huge);
            hk_zero_k.update(key, huge);
            break;
        }
        case 6: {
            // Point query + invariant checks mid-stream
            (void)hk_pow2.estimate(key);
            (void)hk_custom.estimate(key);
            (void)hk_zero_k.estimate(key);
            break;
        }
        case 7: {
            // Reset and verify clean slate
            if (raw_count == 0U) {
                hk_pow2.clear();
                hk_custom.clear();
                hk_zero_k.clear();
                hk_exact.clear();
                exact_oracle.clear();
                if (!hk_pow2.top_k().empty() || hk_pow2.estimate(key) != 0ULL) {
                    __builtin_trap();
                }
            }
            break;
        }
        default:
            break;
        }
    }

    verify_top_k_invariants(hk_pow2, bytes_pow2);
    verify_top_k_invariants(hk_custom, bytes_custom);
    verify_top_k_invariants(hk_zero_k, bytes_zero_k);
    verify_top_k_invariants(hk_exact, bytes_exact);

    // Exact differential oracle verification for <= K distinct keys on wide table
    for (const auto& [k, true_f] : exact_oracle) {
        if (hk_exact.estimate(k) != true_f) {
            __builtin_trap();
        }
    }

    return 0;
}

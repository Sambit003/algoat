#include "algoat/sketches/count_sketch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>

using namespace algoat::sketches;

namespace {

// Independent pure-scalar reference oracle mirroring the CountSketch mathematical model
// (no SIMD, no sorting network — uses std::sort + scalar int64_t clamping + scalar double sum).
template <std::size_t Depth, std::size_t Width> class ScalarOracleCountSketch {
public:
    explicit ScalarOracleCountSketch(uint64_t seed) noexcept {
        uint64_t state = seed;
        for (std::size_t j = 0; j < Depth; ++j) {
            state += 0x9e3779b97f4a7c15ULL;
            row_seeds_[j] = detail::splitmix64(state);
        }
        clear();
    }

    void update(uint64_t key, int64_t weight) noexcept {
        if (weight == 0) {
            return;
        }
        constexpr int64_t kSatSpan = int64_t{1} << 32;
        const int64_t cw = std::clamp(weight, -kSatSpan, kSatSpan);
        const uint64_t base = detail::hash_item(key);
        for (std::size_t j = 0; j < Depth; ++j) {
            const uint64_t h = detail::splitmix64(base ^ row_seeds_[j]);
            const std::size_t b = bucket_index(h);
            const int64_t delta = ((h >> 63) != 0ULL) ? cw : -cw;
            const int64_t sum = static_cast<int64_t>(table_[j][b]) + delta;
            table_[j][b] = static_cast<int32_t>(std::clamp<int64_t>(
                sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
        }
    }

    [[nodiscard]] int64_t estimate(uint64_t key) const noexcept {
        const uint64_t base = detail::hash_item(key);
        std::array<int64_t, Depth> vals{};
        for (std::size_t j = 0; j < Depth; ++j) {
            const uint64_t h = detail::splitmix64(base ^ row_seeds_[j]);
            const std::size_t b = bucket_index(h);
            const int64_t c = static_cast<int64_t>(table_[j][b]);
            vals[j] = ((h >> 63) != 0ULL) ? c : -c;
        }
        return oracle_median(vals);
    }

    [[nodiscard]] double estimate_f2() const noexcept {
        return inner_product(*this);
    }

    [[nodiscard]] double inner_product(const ScalarOracleCountSketch& other) const noexcept {
        std::array<double, Depth> vals{};
        for (std::size_t j = 0; j < Depth; ++j) {
            double acc = 0.0;
            for (std::size_t b = 0; b < Width; ++b) {
                acc += static_cast<double>(table_[j][b]) * static_cast<double>(other.table_[j][b]);
            }
            vals[j] = acc;
        }
        return oracle_median(vals);
    }

    void merge(const ScalarOracleCountSketch& other) noexcept {
        for (std::size_t j = 0; j < Depth; ++j) {
            for (std::size_t b = 0; b < Width; ++b) {
                const int64_t sum =
                    static_cast<int64_t>(table_[j][b]) + static_cast<int64_t>(other.table_[j][b]);
                table_[j][b] = static_cast<int32_t>(std::clamp<int64_t>(
                    sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
            }
        }
    }

    void clear() noexcept {
        for (auto& row : table_) {
            row.fill(0);
        }
    }

private:
    template <typename T>
    [[nodiscard]] static T oracle_median(std::array<T, Depth>& vals) noexcept {
        std::sort(vals.begin(), vals.end());
        if constexpr ((Depth & 1U) != 0U) {
            return vals[Depth / 2];
        } else if constexpr (std::is_integral_v<T>) {
            const T lo = vals[Depth / 2 - 1];
            const T hi = vals[Depth / 2];
            const T m = std::midpoint(lo, hi);
            const uint64_t sum_odd = (static_cast<uint64_t>(lo) ^ static_cast<uint64_t>(hi)) & 1ULL;
            const uint64_t mid_odd = static_cast<uint64_t>(m) & 1ULL;
            return m + static_cast<T>(sum_odd & mid_odd);
        } else {
            return std::midpoint(vals[Depth / 2 - 1], vals[Depth / 2]);
        }
    }

    [[nodiscard]] static constexpr std::size_t bucket_index(uint64_t h) noexcept {
        if constexpr (std::has_single_bit(Width)) {
            return static_cast<std::size_t>(h & (Width - 1U));
        } else {
            return static_cast<std::size_t>(
                (static_cast<uint64_t>(static_cast<uint32_t>(h)) * static_cast<uint64_t>(Width)) >>
                32);
        }
    }

    std::array<std::array<int32_t, Width>, Depth> table_{};
    std::array<uint64_t, Depth> row_seeds_{};
};

[[nodiscard]] bool approx_equal(double a, double b) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    const double scale = std::max({1.0, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= 1e-11 * scale;
}

template <std::size_t Depth, std::size_t Width>
void run_differential_case(const uint8_t* data, std::size_t size, uint64_t seed) {
    CountSketch<uint64_t, Depth, Width> dut_a(seed);
    CountSketch<uint64_t, Depth, Width> dut_b(seed);
    ScalarOracleCountSketch<Depth, Width> ref_a(seed);
    ScalarOracleCountSketch<Depth, Width> ref_b(seed);

    std::size_t offset = 0;
    while (offset + 4 <= size) {
        const uint8_t op = data[offset] & 0x07U;
        const uint64_t key = static_cast<uint64_t>(data[offset + 1]);
        int16_t raw_w = 0;
        std::memcpy(&raw_w, data + offset + 2, sizeof(int16_t));
        offset += 4;

        switch (op) {
        case 0:
        case 1: {
            const int64_t w = static_cast<int64_t>(raw_w);
            dut_a.update(key, w);
            ref_a.update(key, w);
            break;
        }
        case 2: {
            const int64_t w = static_cast<int64_t>(raw_w) * 100000LL;
            dut_b.update(key, w);
            ref_b.update(key, w);
            break;
        }
        case 3: {
            // Extreme saturation weights exercising INT64_MIN / INT64_MAX / INT32_MIN / INT32_MAX
            int64_t extreme = 0;
            switch (static_cast<uint16_t>(raw_w) & 3U) {
            case 0:
                extreme = std::numeric_limits<int64_t>::max();
                break;
            case 1:
                extreme = std::numeric_limits<int64_t>::min();
                break;
            case 2:
                extreme = std::numeric_limits<int32_t>::max();
                break;
            default:
                extreme = std::numeric_limits<int32_t>::min();
                break;
            }
            if ((raw_w & 4) != 0) {
                dut_a.update(key, extreme);
                ref_a.update(key, extreme);
            } else {
                dut_b.update(key, extreme);
                ref_b.update(key, extreme);
            }
            break;
        }
        case 4: {
            dut_a.merge(dut_b);
            ref_a.merge(ref_b);
            break;
        }
        case 5: {
            dut_a.merge(dut_a);
            ref_a.merge(ref_a);
            break;
        }
        case 6: {
            if (dut_a.estimate(key) != ref_a.estimate(key)) {
                __builtin_trap();
            }
            if (!approx_equal(dut_a.estimate_f2(), ref_a.estimate_f2())) {
                __builtin_trap();
            }
            if (!approx_equal(dut_a.inner_product(dut_b), ref_a.inner_product(ref_b))) {
                __builtin_trap();
            }
            break;
        }
        case 7: {
            if (raw_w == 0) {
                dut_a.clear();
                ref_a.clear();
            }
            break;
        }
        default:
            break;
        }
    }

    for (uint64_t k = 0; k < 16; ++k) {
        if (dut_a.estimate(k) != ref_a.estimate(k) || dut_b.estimate(k) != ref_b.estimate(k)) {
            __builtin_trap();
        }
    }
    if (!approx_equal(dut_a.estimate_f2(), ref_a.estimate_f2()) ||
        !approx_equal(dut_b.estimate_f2(), ref_b.estimate_f2()) ||
        !approx_equal(dut_a.inner_product(dut_b), ref_a.inner_product(ref_b))) {
        __builtin_trap();
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    if (size < 4) {
        return 0;
    }

    // Exercise default SIMD-aligned 5x64, even/non-pow2 4x50, large-depth 17x23, and minimal 1x1
    run_differential_case<5, 64>(data, size, 0x11112222ULL);
    run_differential_case<4, 50>(data, size, 0x33334444ULL);
    run_differential_case<17, 23>(data, size, 0x55556666ULL);
    run_differential_case<1, 1>(data, size, 0x77778888ULL);

    return 0;
}

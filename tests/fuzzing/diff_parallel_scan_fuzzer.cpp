#include "algoat/parallel/parallel_scan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <numeric>
#include <span>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 2U) {
        return 0;
    }

    const std::uint8_t mode = data[0];
    const std::int64_t init = static_cast<std::int64_t>(static_cast<std::int8_t>(data[1]));
    const std::size_t payload_bytes = size - 2U;

    std::vector<std::int64_t> input;
    input.reserve(payload_bytes);
    for (std::size_t i = 2U; i < size; ++i) {
        input.push_back(static_cast<std::int64_t>(static_cast<std::int8_t>(data[i])));
    }

    // Occasionally tile input above kParallelScanThreshold to fuzz the multi-threaded path.
    if ((mode & 0x80U) != 0U && !input.empty() && input.size() < 40000U) {
        const std::size_t base_n = input.size();
        const std::size_t target_n = 33000U + (base_n % 512U);
        input.reserve(target_n);
        for (std::size_t i = base_n; i < target_n; ++i) {
            input.push_back(input[i % base_n]);
        }
    }

    const auto scan_type =
        ((mode & 0x01U) == 0U) ? algoat::parallel::ScanType::Inclusive
                               : algoat::parallel::ScanType::Exclusive;

    auto actual = input;
    algoat::parallel::parallel_scan(actual.begin(), actual.end(), std::plus<>{}, init, scan_type);

    std::vector<std::int64_t> expected(input.size());
    if (scan_type == algoat::parallel::ScanType::Inclusive) {
        std::inclusive_scan(input.begin(), input.end(), expected.begin(), std::plus<>{}, init);
    } else {
        std::exclusive_scan(input.begin(), input.end(), expected.begin(), init, std::plus<>{});
    }
    if (actual != expected) {
        std::abort();
    }

    std::vector<std::int64_t> copied(input.size());
    algoat::parallel::parallel_scan_copy(input.begin(), input.end(), copied.begin(), std::plus<>{},
                                         init, scan_type);
    if (copied != expected) {
        std::abort();
    }

    const std::int64_t threshold = static_cast<std::int64_t>((mode & 0x3EU) >> 1U) - 16LL;
    auto pred = [threshold](std::int64_t v) { return v >= threshold; };
    auto filtered = algoat::parallel::parallel_filter(std::span<const std::int64_t>{input}, pred);
    std::vector<std::int64_t> filtered_expected;
    std::copy_if(input.begin(), input.end(), std::back_inserter(filtered_expected), pred);
    if (filtered != filtered_expected) {
        std::abort();
    }

    return 0;
}

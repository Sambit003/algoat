#include "algoat/ann/product_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 6U) {
        return 0;
    }

    const std::size_t m = static_cast<std::size_t>((data[0] % 5U) + 1U);
    const std::size_t sub_dim = static_cast<std::size_t>((data[1] % 8U) + 1U);
    const std::size_t dim = m * sub_dim;
    const std::size_t k = static_cast<std::size_t>((data[2] % 16U) + 1U);
    const std::size_t iters = static_cast<std::size_t>((data[3] % 4U) + 1U);
    const std::uint64_t seed = static_cast<std::uint64_t>(data[4]);

    const std::size_t payload = size - 5U;
    const std::size_t n = std::min<std::size_t>(payload / dim, 64U);
    if (n == 0U) {
        return 0;
    }

    std::vector<float> vectors(n * dim);
    for (std::size_t i = 0U; i < n * dim; ++i) {
        vectors[i] = static_cast<float>(static_cast<std::int8_t>(data[5U + i])) * 0.1f;
    }

    algoat::ann::ProductQuantizer pq(dim, algoat::ann::PQConfig{m, k, iters, seed});
    pq.train(vectors, n);

    std::vector<std::uint8_t> codes(n * m);
    pq.encode_batch(vectors, n, codes);

    std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(n));
    pq.pack_codes_quick_adc(codes, n, packed);

    const std::span<const float> query{vectors.data(), dim};
    const auto table = pq.precompute_adc_table(query);
    std::vector<float> batch_dists(n);
    std::vector<float> quick_unpacked(n);
    std::vector<float> quick_packed(n);
    table.distance_to_codes(codes, n, batch_dists);
    table.distance_to_codes_quick_adc(codes, n, quick_unpacked);
    table.distance_to_packed_codes_quick_adc(packed, n, quick_packed);

    const float max_dist = *std::max_element(batch_dists.begin(), batch_dists.end());
    const float quick_tol = std::max(0.5f, max_dist * 0.03f);

    std::vector<float> decoded(dim);
    for (std::size_t i = 0U; i < n; ++i) {
        const std::span<const std::uint8_t> code{codes.data() + i * m, m};
        const float adc = table.distance_to_code(code);
        if (!std::isfinite(adc) || adc < 0.0f ||
            std::fabs(adc - batch_dists[i]) > std::max(1e-4f, adc * 1e-5f)) {
            std::abort();
        }
        if (!std::isfinite(quick_unpacked[i]) || std::fabs(quick_unpacked[i] - adc) > quick_tol ||
            !std::isfinite(quick_packed[i]) || std::fabs(quick_packed[i] - adc) > quick_tol) {
            std::abort();
        }
        pq.decode(code, decoded);
        float ref = 0.0f;
        for (std::size_t j = 0U; j < dim; ++j) {
            const float diff = query[j] - decoded[j];
            ref += diff * diff;
        }
        if (std::fabs(adc - ref) > std::max(1e-2f, ref * 1e-3f)) {
            std::abort();
        }
    }

    // Verify argmin optimality for query (vector 0)
    std::vector<std::uint8_t> code0(codes.begin(), codes.begin() + static_cast<std::ptrdiff_t>(m));
    const float chosen = table.distance_to_code(code0);
    for (std::size_t sub = 0U; sub < m; ++sub) {
        std::vector<std::uint8_t> alt = code0;
        for (std::size_t c = 0U; c < k; ++c) {
            alt[sub] = static_cast<std::uint8_t>(c);
            if (chosen > table.distance_to_code(alt) + 1e-2f) {
                std::abort();
            }
        }
    }

    return 0;
}

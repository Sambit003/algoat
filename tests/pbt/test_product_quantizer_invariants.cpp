#include "algoat/ann/product_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <span>
#include <vector>

namespace {

using algoat::ann::PQConfig;
using algoat::ann::ProductQuantizer;

TEST(ProductQuantizerPBT, AdcQuickAdcAndArgminOptimalityInvariants) {
    rc::check(
        "ADC, Quick-ADC (packed/unpacked), and encode argmin match exact L2 invariants",
        [](std::uint8_t m_raw, std::uint8_t sub_dim_raw, std::uint8_t k_raw, std::uint32_t seed) {
            const std::size_t m = static_cast<std::size_t>((m_raw % 5U) + 1U);
            const std::size_t sub_dim = static_cast<std::size_t>((sub_dim_raw % 9U) + 1U);
            const std::size_t dim = m * sub_dim;
            const std::size_t k = static_cast<std::size_t>((k_raw % 16U) + 1U);
            const std::size_t n = std::max<std::size_t>(k * 3U, 35U);

            std::vector<float> data(n * dim);
            std::uint32_t s = seed ^ 0x9E3779B9U;
            auto next_f = [&s]() -> float {
                s ^= s << 13U;
                s ^= s >> 17U;
                s ^= s << 5U;
                return (static_cast<float>(s % 2001U) - 1000.0f) * 0.01f;
            };
            for (float& v : data) {
                v = next_f();
            }

            ProductQuantizer pq(dim, PQConfig{m, k, 6U, seed});
            pq.train(data, n);

            std::vector<std::uint8_t> codes(n * m);
            pq.encode_batch(data, n, codes);

            std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(n));
            pq.pack_codes_quick_adc(codes, n, packed);

            std::vector<float> query(dim);
            for (float& v : query) {
                v = next_f();
            }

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
                RC_ASSERT(adc >= 0.0f);
                RC_ASSERT(std::isfinite(adc));
                RC_ASSERT(std::fabs(adc - batch_dists[i]) <= std::max(1e-4f, adc * 1e-5f));
                RC_ASSERT(std::fabs(quick_unpacked[i] - adc) <= quick_tol);
                RC_ASSERT(std::fabs(quick_packed[i] - adc) <= quick_tol);

                pq.decode(code, decoded);
                float ref = 0.0f;
                for (std::size_t j = 0U; j < dim; ++j) {
                    const float diff = query[j] - decoded[j];
                    ref += diff * diff;
                }
                const float tol = std::max(1e-3f, ref * 1e-4f);
                RC_ASSERT(std::fabs(adc - ref) <= tol);
            }

            // Verify exact argmin optimality on the first vector across every subspace/k.
            const std::span<const float> x0{data.data(), dim};
            const auto self_tbl = pq.precompute_adc_table(x0);
            std::vector<std::uint8_t> code0(codes.begin(),
                                            codes.begin() + static_cast<std::ptrdiff_t>(m));
            const float chosen = self_tbl.distance_to_code(code0);
            for (std::size_t sub = 0U; sub < m; ++sub) {
                std::vector<std::uint8_t> alt = code0;
                for (std::size_t c = 0U; c < k; ++c) {
                    alt[sub] = static_cast<std::uint8_t>(c);
                    RC_ASSERT(chosen <= self_tbl.distance_to_code(alt) + 1e-3f);
                }
            }
        });
}

TEST(ProductQuantizerPBT, ParallelEncodeBatchMatchesSingleEncode) {
    rc::check("Parallel encode_batch (N >= 1024) matches single-vector encode bit-for-bit",
              [](std::uint8_t m_raw, std::uint32_t seed) {
                  const std::size_t m = static_cast<std::size_t>((m_raw % 4U) + 1U);
                  const std::size_t dim = m * 4U;
                  constexpr std::size_t kN = 1100U;

                  std::vector<float> data(kN * dim);
                  std::uint32_t s = seed ^ 0xA5A5A5A5U;
                  for (float& v : data) {
                      s ^= s << 13U;
                      s ^= s >> 17U;
                      s ^= s << 5U;
                      v = (static_cast<float>(s % 1001U) - 500.0f) * 0.02f;
                  }

                  ProductQuantizer pq(dim, PQConfig{m, 16U, 4U, seed});
                  pq.train(data, kN);

                  std::vector<std::uint8_t> batch_codes(kN * m);
                  pq.encode_batch(data, kN, batch_codes);

                  std::vector<std::uint8_t> single(m);
                  for (std::size_t i = 0U; i < kN; i += 37U) {
                      pq.encode(std::span<const float>{data.data() + i * dim, dim}, single);
                      for (std::size_t sub = 0U; sub < m; ++sub) {
                          RC_ASSERT(batch_codes[i * m + sub] == single[sub]);
                      }
                  }
              });
}

} // namespace

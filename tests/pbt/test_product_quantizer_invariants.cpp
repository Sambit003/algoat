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

TEST(ProductQuantizerPBT, AdcMatchesExactDecodedL2AndIsNonNegative) {
    rc::check("ADC PrecomputedTable matches exact squared L2 to decoded vector",
              [](std::uint8_t m_raw, std::uint8_t sub_dim_raw, std::uint8_t k_raw,
                 std::uint32_t seed) {
                  const std::size_t m = static_cast<std::size_t>((m_raw % 4U) + 1U);
                  const std::size_t sub_dim = static_cast<std::size_t>((sub_dim_raw % 9U) + 1U);
                  const std::size_t dim = m * sub_dim;
                  const std::size_t k = static_cast<std::size_t>((k_raw % 16U) + 2U);
                  const std::size_t n = k * 3U;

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

                  std::vector<float> query(dim);
                  for (float& v : query) {
                      v = next_f();
                  }

                  const auto table = pq.precompute_adc_table(query);
                  std::vector<float> batch_dists(n);
                  table.distance_to_codes(codes, n, batch_dists);

                  std::vector<float> decoded(dim);
                  for (std::size_t i = 0U; i < n; ++i) {
                      const std::span<const std::uint8_t> code{codes.data() + i * m, m};
                      const float adc = table.distance_to_code(code);
                      RC_ASSERT(adc >= 0.0f);
                      RC_ASSERT(std::isfinite(adc));
                      RC_ASSERT(std::fabs(adc - batch_dists[i]) <= std::max(1e-4f, adc * 1e-5f));

                      pq.decode(code, decoded);
                      float ref = 0.0f;
                      for (std::size_t j = 0U; j < dim; ++j) {
                          const float diff = query[j] - decoded[j];
                          ref += diff * diff;
                      }
                      const float tol = std::max(1e-3f, ref * 1e-4f);
                      RC_ASSERT(std::fabs(adc - ref) <= tol);
                  }
              });
}

} // namespace

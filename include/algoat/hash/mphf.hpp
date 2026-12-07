#pragma once

#include "algoat/hash/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <istream>
#include <iterator>
#include <limits>
#include <mutex>
#include <numbers>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64) || defined(_M_ARM64EC))
#include <intrin.h>
#endif

namespace algoat::hash {

/// \brief Configuration parameters for Minimal Perfect Hash Function construction.
struct MPHFConfig {
    double bits_per_key{3.0}; // Tuning parameter controlling space/speed trade-off (2.0-3.5)
    std::uint64_t seed{13374242ULL};
};

namespace detail::mphf {

// ─── Portable Low-Level Bit & Arithmetic Primitives ───────────────────────────

/// \brief Returns the high 64 bits of the unsigned 128-bit product a * b.
[[nodiscard]] inline std::uint64_t mulhi64(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    __extension__ const unsigned __int128 prod =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return static_cast<std::uint64_t>(prod >> 64U);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64) || defined(_M_ARM64EC))
    return __umulh(a, b);
#else
    const std::uint64_t ha = a >> 32U;
    const std::uint64_t la = static_cast<std::uint32_t>(a);
    const std::uint64_t hb = b >> 32U;
    const std::uint64_t lb = static_cast<std::uint32_t>(b);
    const std::uint64_t rh = ha * hb;
    const std::uint64_t rm0 = ha * lb;
    const std::uint64_t rm1 = hb * la;
    const std::uint64_t rl = la * lb;
    const std::uint64_t t = rl + (rm0 << 32U);
    const std::uint64_t c1 = (t < rl) ? 1ULL : 0ULL;
    const std::uint64_t lo = t + (rm1 << 32U);
    const std::uint64_t c2 = (lo < t) ? 1ULL : 0ULL;
    return rh + (rm0 >> 32U) + (rm1 >> 32U) + c1 + c2;
#endif
}

/// \brief Lemire's division-free uniform range reduction: maps 64-bit hash into [0, range).
[[nodiscard]] inline std::uint64_t fastrange64(std::uint64_t h, std::uint64_t range) noexcept {
    return mulhi64(h, range);
}

/// \brief Full-avalanche 64-bit bijective mixer (Stafford Mix13 / SplitMix64 finalizer).
[[nodiscard]] inline std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

/// \brief Portable 0-indexed broadword select64 (returns bit index of the k-th set bit).
[[nodiscard]] inline unsigned select64(std::uint64_t x, unsigned k) noexcept {
    assert(k < static_cast<unsigned>(std::popcount(x)));
    constexpr std::uint64_t kH8 = 0x8080808080808080ULL;
    constexpr std::uint64_t kL8 = 0x0101010101010101ULL;
    constexpr std::uint64_t kIncr8 = 0x8040201008040201ULL;

    std::uint64_t s = x - ((x & 0xAAAAAAAAAAAAAAAAULL) >> 1U);
    s = (s & 0x3333333333333333ULL) + ((s >> 2U) & 0x3333333333333333ULL);
    s = ((s + (s >> 4U)) & 0x0F0F0F0F0F0F0F0FULL) * kL8;

    const std::uint64_t k8 = static_cast<std::uint64_t>(k) * kL8;
    const std::uint64_t leq = (((k8 | kH8) - s) & kH8) >> 7U;
    const unsigned place = static_cast<unsigned>(((leq * kL8) >> 53U) & ~7ULL);

    const std::uint64_t byte_rank =
        static_cast<std::uint64_t>(k) - (((s << 8U) >> place) & 0xFFULL);
    const std::uint64_t spread = (((x >> place) & 0xFFULL) * kL8) & kIncr8;
    const std::uint64_t bit_sums = (((spread + 0x7F7F7F7F7F7F7F7FULL) & kH8) >> 7U) * kL8;
    const std::uint64_t bit_leq = ((((byte_rank * kL8) | kH8) - bit_sums) & kH8) >> 7U;
    return place + static_cast<unsigned>((bit_leq * kL8) >> 56U);
}

/// \brief Finds the global bit index of the `rank`-th (0-indexed) 1-bit at or after `start_bit`.
[[nodiscard]] inline std::size_t select1_from(const std::uint64_t* words, std::size_t start_bit,
                                              std::size_t rank) noexcept {
    std::size_t w = start_bit >> 6U;
    const unsigned b = static_cast<unsigned>(start_bit & 63U);
    std::uint64_t word = words[w] & (~0ULL << b);
    unsigned pop = static_cast<unsigned>(std::popcount(word));
    if (rank < pop) {
        return (w << 6U) + static_cast<std::size_t>(select64(word, static_cast<unsigned>(rank)));
    }
    rank -= pop;
    ++w;
    for (;;) {
        word = words[w];
        pop = static_cast<unsigned>(std::popcount(word));
        if (rank < pop) {
            return (w << 6U) +
                   static_cast<std::size_t>(select64(word, static_cast<unsigned>(rank)));
        }
        rank -= pop;
        ++w;
    }
}

/// \brief UB-free 64-bit bit-window load at arbitrary bit_pos from a padded uint64_t buffer.
/// \pre words has at least (bit_pos >> 6) + 2 elements.
[[nodiscard]] inline std::uint64_t load_bit_window(const std::uint64_t* words,
                                                   std::size_t bit_pos) noexcept {
    const std::size_t w = bit_pos >> 6U;
    const unsigned b = static_cast<unsigned>(bit_pos & 63U);
    return (words[w] >> b) | ((words[w + 1U] << 1U) << (63U - b));
}

[[nodiscard]] inline constexpr std::uint64_t bit_mask(unsigned width) noexcept {
    return (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
}

// ─── Endian-Safe Checked Binary Stream I/O ────────────────────────────────────

inline void write_u8(std::ostream& os, std::uint8_t v) {
    os.put(static_cast<char>(v));
    if (!os) {
        throw std::runtime_error("MPHF serialization failed while writing uint8");
    }
}

inline void write_u32_le(std::ostream& os, std::uint32_t v) {
    if constexpr (std::endian::native == std::endian::big) {
        v = swap32(v);
    }
    const auto bytes = std::bit_cast<std::array<char, sizeof(v)>>(v);
    os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!os) {
        throw std::runtime_error("MPHF serialization failed while writing uint32");
    }
}

inline void write_u64_le(std::ostream& os, std::uint64_t v) {
    if constexpr (std::endian::native == std::endian::big) {
        v = swap64(v);
    }
    const auto bytes = std::bit_cast<std::array<char, sizeof(v)>>(v);
    os.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!os) {
        throw std::runtime_error("MPHF serialization failed while writing uint64");
    }
}

inline void write_u64_vec_le(std::ostream& os, const std::vector<std::uint64_t>& vec) {
    write_u64_le(os, static_cast<std::uint64_t>(vec.size()));
    if (vec.empty()) {
        return;
    }
    if constexpr (std::endian::native == std::endian::little) {
        os.write(reinterpret_cast<const char*>(vec.data()),
                 static_cast<std::streamsize>(vec.size() * sizeof(std::uint64_t)));
        if (!os) {
            throw std::runtime_error("MPHF serialization failed while writing uint64 vector");
        }
    } else {
        for (const std::uint64_t w : vec) {
            write_u64_le(os, w);
        }
    }
}

[[nodiscard]] inline std::uint8_t read_u8(std::istream& is) {
    char c = 0;
    if (!is.get(c)) {
        throw std::runtime_error("MPHF deserialization failed: unexpected EOF reading uint8");
    }
    return static_cast<std::uint8_t>(c);
}

[[nodiscard]] inline std::uint32_t read_u32_le(std::istream& is) {
    std::array<char, sizeof(std::uint32_t)> bytes{};
    if (!is.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("MPHF deserialization failed: unexpected EOF reading uint32");
    }
    auto v = std::bit_cast<std::uint32_t>(bytes);
    if constexpr (std::endian::native == std::endian::big) {
        v = swap32(v);
    }
    return v;
}

[[nodiscard]] inline std::uint64_t read_u64_le(std::istream& is) {
    std::array<char, sizeof(std::uint64_t)> bytes{};
    if (!is.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("MPHF deserialization failed: unexpected EOF reading uint64");
    }
    auto v = std::bit_cast<std::uint64_t>(bytes);
    if constexpr (std::endian::native == std::endian::big) {
        v = swap64(v);
    }
    return v;
}

/// \brief Reads `count` little-endian uint64_t words in bounded chunks (prevents OOM on corrupt
/// I/O).
[[nodiscard]] inline std::vector<std::uint64_t> read_u64_vec_chunked(std::istream& is,
                                                                     std::uint64_t count) {
    std::vector<std::uint64_t> out;
    if (count == 0ULL) {
        return out;
    }

    constexpr std::size_t kChunkWords = 4096U;
    std::array<std::uint64_t, kChunkWords> chunk{};
    std::uint64_t remaining = count;
    while (remaining > 0ULL) {
        const std::size_t batch =
            static_cast<std::size_t>(std::min<std::uint64_t>(remaining, kChunkWords));
        if (!is.read(reinterpret_cast<char*>(chunk.data()),
                     static_cast<std::streamsize>(batch * sizeof(std::uint64_t)))) {
            throw std::runtime_error("MPHF deserialization failed: truncated uint64 vector");
        }
        if constexpr (std::endian::native == std::endian::big) {
            for (std::size_t i = 0U; i < batch; ++i) {
                chunk[i] = swap64(chunk[i]);
            }
        }
        out.insert(out.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(batch));
        remaining -= batch;
    }
    return out;
}

/// \brief Reads a length-prefixed uint64_t vector asserting exact word count equality.
[[nodiscard]] inline std::vector<std::uint64_t> read_u64_vec_le(std::istream& is,
                                                                std::size_t expected_count) {
    const std::uint64_t count = read_u64_le(is);
    if (count != static_cast<std::uint64_t>(expected_count)) {
        throw std::runtime_error("MPHF deserialization failed: vector word count mismatch");
    }
    return read_u64_vec_chunked(is, count);
}

// ─── 128-Bit Seeded Key Hashing ───────────────────────────────────────────────

struct Hash128 {
    std::uint64_t h1;
    std::uint64_t h2;
};

[[nodiscard]] inline Hash128 expand_hash_128(std::uint64_t raw, std::uint64_t seed) noexcept {
    constexpr std::uint64_t kSeedOffset1 = 0x9E3779B97F4A7C15ULL;
    constexpr std::uint64_t kRawOffset2 = 0xBF58476D1CE4E5B9ULL;
    constexpr std::uint64_t kSeedMul2 = 0x94D049BB133111EBULL;
    return Hash128{mix64(raw ^ (seed + kSeedOffset1)),
                   mix64((raw + kRawOffset2) ^ (seed * kSeedMul2 + 1ULL))};
}

template <typename Key, typename Hash>
[[nodiscard]] inline Hash128 hash_key_128(const Key& key, std::uint64_t seed,
                                          const Hash& hasher) noexcept {
    if constexpr (std::is_same_v<Hash, std::hash<Key>>) {
        if constexpr (std::is_same_v<Key, std::string> || std::is_same_v<Key, std::string_view>) {
            const auto h = xxhash3_128(std::string_view{key}, seed);
            return Hash128{h[0], h[1]};
        } else if constexpr (ByteSpannable<Key>) {
            const auto h = xxhash3_128(std::as_bytes(std::span{key}), seed);
            return Hash128{h[0], h[1]};
        } else if constexpr (std::is_integral_v<Key> || std::is_enum_v<Key>) {
            return expand_hash_128(static_cast<std::uint64_t>(key), seed);
        } else if constexpr (std::is_pointer_v<Key>) {
            return expand_hash_128(
                static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(key)), seed);
        } else if constexpr (std::is_floating_point_v<Key>) {
            const Key normalized = (key == Key{0}) ? Key{0} : key;
            if constexpr (std::is_same_v<Key, float>) {
                return expand_hash_128(
                    static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(normalized)), seed);
            } else if constexpr (std::is_same_v<Key, double>) {
                return expand_hash_128(std::bit_cast<std::uint64_t>(normalized), seed);
            } else {
                // Delegate long double to std::hash to avoid indeterminate 80-bit padding bytes
                return expand_hash_128(static_cast<std::uint64_t>(hasher(normalized)), seed);
            }
        } else {
            return expand_hash_128(static_cast<std::uint64_t>(hasher(key)), seed);
        }
    } else {
        if constexpr (requires {
                          {
                              hasher(key, seed)
                          } -> std::convertible_to<std::array<std::uint64_t, 2>>;
                      }) {
            const std::array<std::uint64_t, 2> h = hasher(key, seed);
            return Hash128{h[0], h[1]};
        } else {
            return expand_hash_128(static_cast<std::uint64_t>(hasher(key)), seed);
        }
    }
}

// ─── Fixed-Width Bit-Packed Vector ────────────────────────────────────────────

class CompactVector {
public:
    CompactVector() = default;

    void init(std::size_t count, unsigned width) {
        assert(width <= 64U);
        size_ = count;
        width_ = width;
        mask_ = bit_mask(width);
        if (count == 0U || width == 0U) {
            words_.clear();
            return;
        }
        const std::size_t total_bits = count * static_cast<std::size_t>(width);
        const std::size_t num_words = (total_bits + 63U) / 64U + 1U; // +1 trailing guard word
        words_.assign(num_words, 0ULL);
    }

    template <typename Int> void build(std::span<const Int> values) {
        if (values.empty()) {
            init(0U, 0U);
            return;
        }
        std::uint64_t max_val = 0ULL;
        for (const auto v : values) {
            max_val = std::max(max_val, static_cast<std::uint64_t>(v));
        }
        const unsigned w = static_cast<unsigned>(std::bit_width(max_val));
        init(values.size(), w);
        if (w == 0U) {
            return;
        }
        for (std::size_t i = 0U; i < values.size(); ++i) {
            set(i, static_cast<std::uint64_t>(values[i]));
        }
    }

    void set(std::size_t index, std::uint64_t value) noexcept {
        assert(index < size_);
        if (width_ == 0U) {
            return;
        }
        const std::uint64_t masked = value & mask_;
        const std::size_t bit_pos = index * static_cast<std::size_t>(width_);
        const std::size_t w = bit_pos >> 6U;
        const unsigned b = static_cast<unsigned>(bit_pos & 63U);
        words_[w] |= (masked << b);
        if (b + width_ > 64U) {
            words_[w + 1U] |= (masked >> (64U - b));
        }
    }

    [[nodiscard]] std::uint64_t get(std::size_t index) const noexcept {
        assert(index < size_);
        if (width_ == 0U) {
            return 0ULL;
        }
        const std::size_t bit_pos = index * static_cast<std::size_t>(width_);
        return load_bit_window(words_.data(), bit_pos) & mask_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

    [[nodiscard]] unsigned width() const noexcept {
        return width_;
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return words_.size() * sizeof(std::uint64_t);
    }

    void clear() noexcept {
        size_ = 0U;
        width_ = 0U;
        mask_ = 0ULL;
        words_.clear();
    }

    void serialize(std::ostream& os) const {
        write_u64_le(os, static_cast<std::uint64_t>(size_));
        write_u8(os, static_cast<std::uint8_t>(width_));
        write_u64_vec_le(os, words_);
    }

    void deserialize(std::istream& is) {
        const std::uint64_t count = read_u64_le(is);
        const std::uint8_t width = read_u8(is);
        if (width > 64U) {
            throw std::runtime_error("MPHF deserialization failed: invalid CompactVector width");
        }
        std::size_t expected_words = 0U;
        if (count > 0U && width > 0U) {
            if (count > (std::numeric_limits<std::size_t>::max() - 64U) / width) {
                throw std::runtime_error(
                    "MPHF deserialization failed: CompactVector size overflow");
            }
            const std::size_t total_bits = static_cast<std::size_t>(count) * width;
            expected_words = (total_bits + 63U) / 64U + 1U;
        }
        auto words = read_u64_vec_le(is, expected_words);
        if (!words.empty()) {
            words.back() = 0ULL; // Enforce trailing guard word invariant
        }
        size_ = static_cast<std::size_t>(count);
        width_ = width;
        mask_ = bit_mask(width_);
        words_ = std::move(words);
    }

private:
    std::size_t size_{0U};
    unsigned width_{0U};
    std::uint64_t mask_{0ULL};
    std::vector<std::uint64_t> words_;
};

// ─── Lightweight Self-Contained Elias-Fano Encoder ────────────────────────────

class CompactEliasFano {
public:
    static constexpr std::size_t kSelectSampleStride = 256U;
    static constexpr unsigned kSelectSampleShift = 8U;

    CompactEliasFano() = default;

    void build(std::span<const std::uint64_t> values) {
        clear();
        n_ = values.size();
        if (n_ == 0U) {
            return;
        }
        const std::uint64_t max_val = values.back();
        const std::uint64_t avg_gap = max_val / static_cast<std::uint64_t>(n_);
        lower_bits_ = (avg_gap > 0ULL) ? static_cast<unsigned>(std::bit_width(avg_gap) - 1U) : 0U;
        if (lower_bits_ > 63U) {
            lower_bits_ = 63U;
        }
        lower_mask_ = bit_mask(lower_bits_);

        lower_.init(n_, lower_bits_);

        const std::size_t max_upper_pos = static_cast<std::size_t>(max_val >> lower_bits_) + n_;
        const std::size_t upper_words_count = (max_upper_pos + 64U) / 64U + 1U;
        upper_words_.assign(upper_words_count, 0ULL);

        const std::size_t num_samples = (n_ + kSelectSampleStride - 1U) / kSelectSampleStride;
        select_samples_.reserve(num_samples);

        for (std::size_t i = 0U; i < n_; ++i) {
            const std::uint64_t v = values[i];
            assert(i == 0U || v >= values[i - 1U]);
            if (lower_bits_ > 0U) {
                lower_.set(i, v & lower_mask_);
            }
            const std::size_t upper_pos = static_cast<std::size_t>(v >> lower_bits_) + i;
            upper_words_[upper_pos >> 6U] |= (1ULL << (upper_pos & 63U));
            if ((i & (kSelectSampleStride - 1U)) == 0U) {
                select_samples_.push_back(upper_pos);
            }
        }
    }

    [[nodiscard]] std::uint64_t at(std::size_t i) const noexcept {
        assert(i < n_);
        const std::size_t pos = select1(i);
        const std::uint64_t hi = static_cast<std::uint64_t>(pos - i);
        if (lower_bits_ == 0U) {
            return hi;
        }
        return (hi << lower_bits_) | lower_.get(i);
    }

    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> at_pair(std::size_t i) const noexcept {
        assert(i + 1U < n_);
        const std::size_t pos0 = select1(i);
        const std::size_t pos1 = next_one(pos0 + 1U);
        const std::uint64_t hi0 = static_cast<std::uint64_t>(pos0 - i);
        const std::uint64_t hi1 = static_cast<std::uint64_t>(pos1 - (i + 1U));
        if (lower_bits_ == 0U) {
            return {hi0, hi1};
        }
        return {(hi0 << lower_bits_) | lower_.get(i), (hi1 << lower_bits_) | lower_.get(i + 1U)};
    }

    [[nodiscard]] std::uint64_t diff(std::size_t i) const noexcept {
        const auto [a, b] = at_pair(i);
        return b - a;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return n_;
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return lower_.heap_bytes() + (upper_words_.size() * sizeof(std::uint64_t)) +
               (select_samples_.size() * sizeof(std::size_t));
    }

    void clear() noexcept {
        n_ = 0U;
        lower_bits_ = 0U;
        lower_mask_ = 0ULL;
        lower_.clear();
        upper_words_.clear();
        select_samples_.clear();
    }

    void serialize(std::ostream& os) const {
        write_u64_le(os, static_cast<std::uint64_t>(n_));
        write_u8(os, static_cast<std::uint8_t>(lower_bits_));
        lower_.serialize(os);
        write_u64_vec_le(os, upper_words_);
    }

    void deserialize(std::istream& is) {
        const std::uint64_t n = read_u64_le(is);
        const std::uint8_t lower_bits = read_u8(is);
        if (lower_bits > 63U) {
            throw std::runtime_error("MPHF deserialization failed: invalid Elias-Fano lower_bits");
        }
        CompactVector lower;
        lower.deserialize(is);
        if (lower.size() != static_cast<std::size_t>(n) || lower.width() != lower_bits) {
            throw std::runtime_error("MPHF deserialization failed: Elias-Fano lower mismatch");
        }
        const std::uint64_t upper_count = read_u64_le(is);
        auto upper = read_u64_vec_chunked(is, upper_count);

        // Reconstruct select_samples_ while verifying cardinality, no shift overflow, and
        // monotonicity
        std::vector<std::size_t> samples;
        std::uint64_t seen_ones = 0ULL;
        if (n > 0U) {
            if (upper.empty()) {
                throw std::runtime_error(
                    "MPHF deserialization failed: empty Elias-Fano upper bitvector for n > 0");
            }
            samples.reserve(
                static_cast<std::size_t>((n + kSelectSampleStride - 1U) / kSelectSampleStride));
            const std::uint64_t max_hi = std::numeric_limits<std::uint64_t>::max() >> lower_bits;
            std::uint64_t prev_val = 0ULL;
            for (std::size_t w = 0U; w < upper.size(); ++w) {
                std::uint64_t word = upper[w];
                while (word != 0ULL) {
                    const unsigned bit = static_cast<unsigned>(std::countr_zero(word));
                    word &= (word - 1ULL);
                    if (seen_ones >= n) {
                        throw std::runtime_error("MPHF deserialization failed: Elias-Fano upper "
                                                 "bitvector cardinality mismatch");
                    }
                    const std::size_t pos = (w << 6U) + static_cast<std::size_t>(bit);
                    if ((seen_ones & (kSelectSampleStride - 1U)) == 0ULL) {
                        samples.push_back(pos);
                    }
                    const std::uint64_t hi = static_cast<std::uint64_t>(pos) - seen_ones;
                    if (hi > max_hi) {
                        throw std::runtime_error(
                            "MPHF deserialization failed: Elias-Fano high-bits shift overflow");
                    }
                    const std::uint64_t val =
                        (lower_bits == 0U)
                            ? hi
                            : ((hi << lower_bits) | lower.get(static_cast<std::size_t>(seen_ones)));
                    if (seen_ones > 0ULL && val < prev_val) {
                        throw std::runtime_error(
                            "MPHF deserialization failed: non-monotonic Elias-Fano sequence");
                    }
                    prev_val = val;
                    ++seen_ones;
                }
            }
        }
        if (seen_ones != n) {
            throw std::runtime_error(
                "MPHF deserialization failed: Elias-Fano upper bitvector cardinality mismatch");
        }

        n_ = static_cast<std::size_t>(n);
        lower_bits_ = lower_bits;
        lower_mask_ = bit_mask(lower_bits_);
        lower_ = std::move(lower);
        upper_words_ = std::move(upper);
        select_samples_ = std::move(samples);
    }

private:
    [[nodiscard]] std::size_t select1(std::size_t i) const noexcept {
        const std::size_t rem = i & (kSelectSampleStride - 1U);
        const std::size_t sample_pos = select_samples_[i >> kSelectSampleShift];
        if (rem == 0U) {
            return sample_pos;
        }
        return select1_from(upper_words_.data(), sample_pos, rem);
    }

    [[nodiscard]] std::size_t next_one(std::size_t start_bit) const noexcept {
        std::size_t w = start_bit >> 6U;
        const unsigned b = static_cast<unsigned>(start_bit & 63U);
        std::uint64_t word = upper_words_[w] & (~0ULL << b);
        while (word == 0ULL) {
            ++w;
            word = upper_words_[w];
        }
        return (w << 6U) + static_cast<std::size_t>(std::countr_zero(word));
    }

    std::size_t n_{0U};
    unsigned lower_bits_{0U};
    std::uint64_t lower_mask_{0ULL};
    CompactVector lower_;
    std::vector<std::uint64_t> upper_words_;
    std::vector<std::size_t> select_samples_;
};

// ─── PTHash Pilot Encoders (Variant-Unified C-C, D-D, EF) ─────────────────────

class DictionarySequence {
public:
    DictionarySequence() = default;

    void build(std::span<const std::uint32_t> values) {
        clear();
        if (values.empty()) {
            return;
        }

        std::vector<std::uint32_t> sorted(values.begin(), values.end());
        std::sort(sorted.begin(), sorted.end());

        std::vector<std::pair<std::size_t, std::uint32_t>> freq_val;
        for (std::size_t i = 0U; i < sorted.size();) {
            std::size_t j = i + 1U;
            while (j < sorted.size() && sorted[j] == sorted[i]) {
                ++j;
            }
            freq_val.emplace_back(j - i, sorted[i]);
            i = j;
        }

        // Sort distinct pilots by descending frequency for L1 cache locality
        std::sort(freq_val.begin(), freq_val.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });

        std::vector<std::uint32_t> dict_vals;
        dict_vals.reserve(freq_val.size());
        std::vector<std::pair<std::uint32_t, std::uint32_t>> val_to_rank;
        val_to_rank.reserve(freq_val.size());
        for (std::size_t r = 0U; r < freq_val.size(); ++r) {
            dict_vals.push_back(freq_val[r].second);
            val_to_rank.emplace_back(freq_val[r].second, static_cast<std::uint32_t>(r));
        }
        std::sort(val_to_rank.begin(), val_to_rank.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<std::uint32_t> ranks(values.size());
        for (std::size_t i = 0U; i < values.size(); ++i) {
            const auto it = std::lower_bound(
                val_to_rank.begin(), val_to_rank.end(), values[i],
                [](const auto& pair, std::uint32_t target) { return pair.first < target; });
            assert(it != val_to_rank.end() && it->first == values[i]);
            ranks[i] = it->second;
        }

        dict_.build(std::span<const std::uint32_t>{dict_vals});
        ranks_.build(std::span<const std::uint32_t>{ranks});
    }

    [[nodiscard]] std::uint64_t access(std::size_t index) const noexcept {
        return dict_.get(static_cast<std::size_t>(ranks_.get(index)));
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return ranks_.size();
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return dict_.heap_bytes() + ranks_.heap_bytes();
    }

    void clear() noexcept {
        dict_.clear();
        ranks_.clear();
    }

    void serialize(std::ostream& os) const {
        dict_.serialize(os);
        ranks_.serialize(os);
    }

    void deserialize(std::istream& is, std::size_t expected_size) {
        CompactVector dict;
        CompactVector ranks;
        dict.deserialize(is);
        ranks.deserialize(is);
        if (ranks.size() != expected_size) {
            throw std::runtime_error("MPHF deserialization failed: dictionary ranks size mismatch");
        }
        if (ranks.size() > 0U) {
            if (dict.size() == 0U) {
                throw std::runtime_error(
                    "MPHF deserialization failed: non-empty ranks with empty dictionary");
            }
            if (ranks.width() > 0U) {
                for (std::size_t i = 0U; i < ranks.size(); ++i) {
                    if (ranks.get(i) >= dict.size()) {
                        throw std::runtime_error(
                            "MPHF deserialization failed: dictionary rank out of bounds");
                    }
                }
            }
        }
        dict_ = std::move(dict);
        ranks_ = std::move(ranks);
    }

private:
    CompactVector dict_;
    CompactVector ranks_;
};

struct CompactDualPilots {
    CompactVector front;
    CompactVector back;

    [[nodiscard]] std::uint64_t access(std::size_t bucket_id,
                                       std::size_t dense_count) const noexcept {
        return (bucket_id < dense_count) ? front.get(bucket_id) : back.get(bucket_id - dense_count);
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return front.heap_bytes() + back.heap_bytes();
    }

    void serialize(std::ostream& os) const {
        front.serialize(os);
        back.serialize(os);
    }

    void deserialize(std::istream& is, std::size_t dense_count, std::size_t sparse_count) {
        front.deserialize(is);
        back.deserialize(is);
        if (front.size() != dense_count || back.size() != sparse_count) {
            throw std::runtime_error(
                "PTHash deserialization failed: CompactDual bucket count mismatch");
        }
    }
};

struct DictionaryDualPilots {
    DictionarySequence front;
    DictionarySequence back;

    [[nodiscard]] std::uint64_t access(std::size_t bucket_id,
                                       std::size_t dense_count) const noexcept {
        return (bucket_id < dense_count) ? front.access(bucket_id)
                                         : back.access(bucket_id - dense_count);
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return front.heap_bytes() + back.heap_bytes();
    }

    void serialize(std::ostream& os) const {
        front.serialize(os);
        back.serialize(os);
    }

    void deserialize(std::istream& is, std::size_t dense_count, std::size_t sparse_count) {
        front.deserialize(is, dense_count);
        back.deserialize(is, sparse_count);
    }
};

struct EliasFanoPilots {
    CompactEliasFano prefix_sums;

    [[nodiscard]] std::uint64_t access(std::size_t bucket_id,
                                       std::size_t /*dense_count*/) const noexcept {
        return prefix_sums.diff(bucket_id);
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return prefix_sums.heap_bytes();
    }

    void serialize(std::ostream& os) const {
        prefix_sums.serialize(os);
    }

    void deserialize(std::istream& is, std::size_t dense_count, std::size_t sparse_count) {
        prefix_sums.deserialize(is);
        if (prefix_sums.size() != dense_count + sparse_count + 1U) {
            throw std::runtime_error(
                "PTHash deserialization failed: EliasFano pilot prefix-sum size mismatch");
        }
    }
};

using PilotStorage = std::variant<CompactDualPilots, DictionaryDualPilots, EliasFanoPilots>;

// ─── Skew Bucketer (FCH / PTHash 60%/30% split) ───────────────────────────────

struct SkewBucketer {
    static constexpr double kDenseKeyShare = 0.6;
    static constexpr double kDenseBucketShare = 0.3;
    static constexpr std::size_t kMinSkewBuckets = 10U;
    static constexpr std::uint64_t kDenseThreshold = static_cast<std::uint64_t>(
        kDenseKeyShare * static_cast<double>(std::numeric_limits<std::uint64_t>::max()));
    static constexpr std::uint64_t kRemapXorSalt = 0x517CC1B727220A95ULL;

    std::size_t num_buckets{0U};
    std::size_t num_dense_buckets{0U};
    std::size_t num_sparse_buckets{0U};
    bool use_skew{false};

    void init(std::size_t m) noexcept {
        num_buckets = m;
        if (m >= kMinSkewBuckets) {
            num_dense_buckets =
                static_cast<std::size_t>(kDenseBucketShare * static_cast<double>(m));
            num_sparse_buckets = m - num_dense_buckets;
            use_skew = (num_dense_buckets > 0U && num_sparse_buckets > 0U);
        } else {
            num_dense_buckets = m;
            num_sparse_buckets = 0U;
            use_skew = false;
        }
    }

    [[nodiscard]] std::size_t bucket(std::uint64_t h1) const noexcept {
        if (!use_skew) {
            return static_cast<std::size_t>(fastrange64(h1, num_buckets));
        }
        const std::uint64_t remapped = mix64(h1 ^ kRemapXorSalt);
        if (h1 < kDenseThreshold) {
            return static_cast<std::size_t>(fastrange64(remapped, num_dense_buckets));
        }
        return num_dense_buckets +
               static_cast<std::size_t>(fastrange64(remapped, num_sparse_buckets));
    }
};

// ─── PTHash Parameter Schedule ────────────────────────────────────────────────

struct PTHashSchedule {
    static constexpr double kMinTargetBpk = 2.0;
    static constexpr double kMaxTargetBpk = 3.5;
    static constexpr double kEliasFanoMaxBpk = 2.50;
    static constexpr double kDictionaryMaxBpk = 3.15;
    static constexpr double kSmallNMaxLambda = 2.0;

    double lambda{4.0};
    double alpha{0.99};
    std::uint8_t encoder_index{1U}; // 0 = CompactDual, 1 = DictionaryDual, 2 = EliasFano

    [[nodiscard]] static PTHashSchedule from_bits_per_key(double requested_bpk,
                                                          std::size_t num_keys) noexcept {
        const double target = std::clamp(requested_bpk, kMinTargetBpk, kMaxTargetBpk);
        PTHashSchedule sched;
        if (target < kEliasFanoMaxBpk) {
            sched.encoder_index = 2U;
            sched.alpha = 0.99;
            const double t = (target - kMinTargetBpk) / (kEliasFanoMaxBpk - kMinTargetBpk);
            sched.lambda = 4.8 - (t * 1.0);
        } else if (target < kDictionaryMaxBpk) {
            sched.encoder_index = 1U;
            const double t = (target - kEliasFanoMaxBpk) / (kDictionaryMaxBpk - kEliasFanoMaxBpk);
            sched.alpha = (target >= 3.0) ? 0.985 : 0.99;
            sched.lambda = 4.6 - (t * 1.1);
        } else {
            sched.encoder_index = 0U;
            const double t = (target - kDictionaryMaxBpk) / (kMaxTargetBpk - kDictionaryMaxBpk);
            sched.alpha = 0.985 - (t * 0.005);
            sched.lambda = 4.0 - (t * 0.6);
        }
        if (num_keys < 32U) {
            sched.lambda = std::min(sched.lambda, kSmallNMaxLambda);
        }
        return sched;
    }
};

/// \brief Computes the slot index for a key hash h2 and pre-mixed pilot hash hp.
[[nodiscard]] inline std::size_t compute_pthash_slot(std::uint64_t h2, std::uint64_t hp,
                                                     std::size_t table_size) noexcept {
    constexpr std::uint64_t kMulSalt = 0x9E3779B97F4A7C15ULL;
    const std::uint64_t hp_mul = (hp ^ kMulSalt) | 1ULL;
    const std::uint64_t mixed = detail::wyhash_impl::wymix(h2 ^ hp, hp_mul);
    return static_cast<std::size_t>(fastrange64(mixed, table_size));
}

// ─── RecSplit Primitives: Memo Table & Separated Fixed/Unary RiceBitVector ────

struct RecSplitMemoEntry {
    std::uint32_t skip_bits;
    std::uint16_t skip_nodes;
    std::uint8_t golomb_param;
    std::uint8_t pad;
};

struct RecSplitMemo {
    static constexpr std::size_t kMaxLeafSize = 24U;
    static constexpr std::size_t kMaxConfigurableBucketSize = 2048U;
    static constexpr std::size_t kMaxBucketSize = 3072U;

    std::size_t leaf_size;
    std::size_t lower_aggr;
    std::size_t upper_aggr;
    std::array<RecSplitMemoEntry, kMaxBucketSize> entries;

    void init(std::size_t ell) {
        assert(ell >= 1U && ell <= kMaxLeafSize);
        leaf_size = ell;
        lower_aggr = ell * std::max<std::size_t>(2U, static_cast<std::size_t>(std::ceil(
                                                         0.35 * static_cast<double>(ell) + 0.5)));
        upper_aggr = lower_aggr * ((ell < 7U) ? 2U
                                              : static_cast<std::size_t>(std::ceil(
                                                    0.21 * static_cast<double>(ell) + 0.9)));

        // Precomputed exact Kiely (2004) optimal Rice parameters for leaf bijections m in [0..24]
        static constexpr std::array<std::uint8_t, kMaxLeafSize + 1U> kBijMemo = {
            0U,  0U,  0U,  1U,  3U,  4U,  5U,  7U,  8U,  10U, 11U, 12U, 14U,
            15U, 16U, 18U, 19U, 21U, 22U, 23U, 25U, 26U, 28U, 29U, 30U};
        static constexpr double kNegLnPhi = -0.48121182505960344750; // -ln((sqrt(5)+1)/2)

        entries.fill(RecSplitMemoEntry{});
        for (std::size_t m = 2U; m < kMaxBucketSize; ++m) {
            if (m <= leaf_size) {
                const std::uint8_t gp = kBijMemo[m];
                entries[m] = RecSplitMemoEntry{gp, 1U, gp, 0U};
                continue;
            }

            std::size_t fanout = 0U;
            std::size_t unit = 0U;
            split_params(m, fanout, unit);

            double prod_sqrt = 1.0;
            std::uint32_t sum_bits = 0U;
            std::uint16_t sum_nodes = 1U;
            std::size_t rem = m;
            for (std::size_t p = 0U; p < fanout; ++p) {
                const std::size_t child = std::min(unit, rem);
                rem -= child;
                prod_sqrt *= std::sqrt(static_cast<double>(child));
                sum_bits += entries[child].skip_bits;
                sum_nodes = static_cast<std::uint16_t>(sum_nodes + entries[child].skip_nodes);
            }

            const double denom =
                std::pow(2.0 * std::numbers::pi, 0.5 * static_cast<double>(fanout - 1U)) *
                prod_sqrt;
            const double prob =
                std::clamp(std::sqrt(static_cast<double>(m)) / denom, 1e-15, 1.0 - 1e-12);
            const double raw_r = std::ceil(std::log2(kNegLnPhi / std::log1p(-prob)));
            const std::uint8_t gp =
                (raw_r > 0.0) ? static_cast<std::uint8_t>(std::min(raw_r, 30.0)) : 0U;
            entries[m] = RecSplitMemoEntry{sum_bits + gp, sum_nodes, gp, 0U};
        }
    }

    void split_params(std::size_t m, std::size_t& fanout, std::size_t& unit) const noexcept {
        if (m > upper_aggr) {
            unit = upper_aggr * (((m / 2U) + upper_aggr - 1U) / upper_aggr);
            fanout = 2U;
        } else if (m > lower_aggr) {
            unit = lower_aggr;
            fanout = (m + lower_aggr - 1U) / lower_aggr;
        } else {
            unit = leaf_size;
            fanout = (m + leaf_size - 1U) / leaf_size;
        }
    }
};

[[nodiscard]] inline const RecSplitMemo& get_recsplit_memo(std::size_t leaf_size) {
    static_assert(std::is_trivially_default_constructible_v<RecSplitMemo> &&
                      std::is_trivially_destructible_v<RecSplitMemo>,
                  "RecSplitMemo must be trivial to avoid dynamic static-init guard variables");
    assert(leaf_size >= 1U && leaf_size <= RecSplitMemo::kMaxLeafSize);
    static std::array<std::once_flag, RecSplitMemo::kMaxLeafSize + 1U> flags{};
    static std::array<RecSplitMemo, RecSplitMemo::kMaxLeafSize + 1U> tables{};
    std::call_once(flags[leaf_size], [leaf_size]() { tables[leaf_size].init(leaf_size); });
    return tables[leaf_size];
}

/// \brief Separated fixed/unary Golomb-Rice bitstream with +2 zero guard words.
class RiceBitVector {
public:
    RiceBitVector() = default;

    void init(std::vector<std::uint64_t> words, std::size_t bit_count) {
        const std::size_t required_words = (bit_count == 0U) ? 2U : ((bit_count + 63U) / 64U + 2U);
        words_ = std::move(words);
        if (words_.size() < required_words) {
            words_.resize(required_words, 0ULL);
        }
        words_[words_.size() - 2U] = 0ULL;
        words_[words_.size() - 1U] = 0ULL;
        bit_count_ = bit_count;
    }

    [[nodiscard]] const std::uint64_t* words() const noexcept {
        return words_.data();
    }

    [[nodiscard]] std::size_t bit_count() const noexcept {
        return bit_count_;
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return words_.size() * sizeof(std::uint64_t);
    }

    [[nodiscard]] std::size_t count_ones_range(std::size_t begin_bit,
                                               std::size_t end_bit) const noexcept {
        if (begin_bit >= end_bit || end_bit > bit_count_) {
            return 0U;
        }
        std::size_t count = 0U;
        std::size_t w = begin_bit >> 6U;
        const std::size_t end_w = (end_bit - 1U) >> 6U;
        const unsigned start_b = static_cast<unsigned>(begin_bit & 63U);
        const unsigned end_b = static_cast<unsigned>((end_bit - 1U) & 63U);

        const std::uint64_t first_mask = ~0ULL << start_b;
        const std::uint64_t last_mask = (end_b == 63U) ? ~0ULL : ((2ULL << end_b) - 1ULL);

        if (w == end_w) {
            return static_cast<std::size_t>(std::popcount(words_[w] & first_mask & last_mask));
        }
        count += static_cast<std::size_t>(std::popcount(words_[w] & first_mask));
        for (++w; w < end_w; ++w) {
            count += static_cast<std::size_t>(std::popcount(words_[w]));
        }
        count += static_cast<std::size_t>(std::popcount(words_[end_w] & last_mask));
        return count;
    }

    [[nodiscard]] bool get_bit(std::size_t pos) const noexcept {
        assert(pos < bit_count_);
        return ((words_[pos >> 6U] >> (pos & 63U)) & 1ULL) != 0ULL;
    }

    void clear() noexcept {
        words_.clear();
        bit_count_ = 0U;
    }

    void serialize(std::ostream& os) const {
        write_u64_le(os, static_cast<std::uint64_t>(bit_count_));
        write_u64_vec_le(os, words_);
    }

    void deserialize(std::istream& is) {
        const std::uint64_t bits = read_u64_le(is);
        if (bits > (std::numeric_limits<std::size_t>::max() - 192U)) {
            throw std::runtime_error(
                "MPHF deserialization failed: RiceBitVector bit_count overflow");
        }
        const std::size_t expected_words =
            (bits == 0U) ? 2U : (static_cast<std::size_t>((bits + 63ULL) / 64ULL) + 2U);
        auto words = read_u64_vec_le(is, expected_words);
        words[words.size() - 2U] = 0ULL;
        words[words.size() - 1U] = 0ULL;
        bit_count_ = static_cast<std::size_t>(bits);
        words_ = std::move(words);
    }

private:
    std::vector<std::uint64_t> words_;
    std::size_t bit_count_{0U};
};

class RiceBitVectorBuilder {
public:
    RiceBitVectorBuilder() = default;

    void reserve_bits(std::size_t bits) {
        words_.reserve((bits + 63U) / 64U + 2U);
    }

    void append_fixed(std::uint64_t value, unsigned width) {
        if (width == 0U) {
            return;
        }
        const std::uint64_t masked = value & bit_mask(width);
        const std::size_t end_bit = bit_count_ + width;
        ensure_words((end_bit + 63U) / 64U);
        const std::size_t w = bit_count_ >> 6U;
        const unsigned b = static_cast<unsigned>(bit_count_ & 63U);
        words_[w] |= (masked << b);
        if (b + width > 64U) {
            words_[w + 1U] |= (masked >> (64U - b));
        }
        bit_count_ = end_bit;
    }

    void append_unary_all(std::span<const std::uint32_t> quotients) {
        for (const std::uint32_t q : quotients) {
            bit_count_ += static_cast<std::size_t>(q);
            const std::size_t w = bit_count_ >> 6U;
            ensure_words(w + 1U);
            words_[w] |= (1ULL << (bit_count_ & 63U));
            ++bit_count_;
        }
    }

    [[nodiscard]] std::size_t bit_length() const noexcept {
        return bit_count_;
    }

    void finalize_into(RiceBitVector& out) {
        out.init(std::move(words_), bit_count_);
        bit_count_ = 0U;
    }

private:
    void ensure_words(std::size_t needed) {
        if (words_.size() < needed) {
            words_.resize(needed, 0ULL);
        }
    }

    std::vector<std::uint64_t> words_;
    std::size_t bit_count_{0U};
};

class RiceReader {
public:
    RiceReader(const std::uint64_t* words, std::size_t fixed_pos, std::size_t unary_pos) noexcept
        : words_(words), fixed_pos_(fixed_pos), unary_pos_(unary_pos) {}

    [[nodiscard]] std::uint64_t read_next(unsigned r) noexcept {
        std::uint64_t fixed = 0ULL;
        if (r > 0U) {
            fixed = load_bit_window(words_, fixed_pos_) & bit_mask(r);
            fixed_pos_ += r;
        }

        std::size_t w = unary_pos_ >> 6U;
        const unsigned b = static_cast<unsigned>(unary_pos_ & 63U);
        const std::uint64_t shifted = words_[w] >> b;
        std::uint64_t q = 0ULL;
        if (shifted != 0ULL) {
            q = static_cast<std::uint64_t>(std::countr_zero(shifted));
        } else {
            q = static_cast<std::uint64_t>(64U - b);
            ++w;
            while (words_[w] == 0ULL) {
                q += 64ULL;
                ++w;
            }
            q += static_cast<std::uint64_t>(std::countr_zero(words_[w]));
        }
        unary_pos_ += static_cast<std::size_t>(q) + 1U;
        return (q << r) | fixed;
    }

    void skip_subtree(std::size_t nodes, std::size_t fixed_len) noexcept {
        fixed_pos_ += fixed_len;
        if (nodes == 0U) {
            return;
        }
        unary_pos_ = select1_from(words_, unary_pos_, nodes - 1U) + 1U;
    }

private:
    const std::uint64_t* words_;
    std::size_t fixed_pos_;
    std::size_t unary_pos_;
};

// Independent per-depth level seeds for RecSplit (generated via SplitMix64)
inline constexpr std::array<std::uint64_t, 64U> kRecSplitStartSeeds = {
    0x106393C187CAE21AULL, 0x6453CEC3F7376937ULL, 0x643E521DDDF2BE98ULL, 0x50C9B9D4A5A2F63BULL,
    0xA1E7D411F59B4A2DULL, 0x3F8C290B7E41D6C5ULL, 0xC9417B8E23D60F41ULL, 0x7B50A3E4C189F27DULL,
    0xE29F641D8C3B50A7ULL, 0x5A1C8E74F902B63DULL, 0x8D473B2A6F1C9E53ULL, 0x2F6E1A94D8B307C9ULL,
    0xB47295E03C1F8A61ULL, 0x91C8462F7A5D0E3BULL, 0x4E39A7D182F6B50DULL, 0xD7851E63B40A92F7ULL,
    0x60A4C839E517D2BFULL, 0xF3B17906A8E42C51ULL, 0x195D2E8C47B6A03FULL, 0x826F94A1D358C7E3ULL,
    0xC41B376E90F258A9ULL, 0x37E08D52B6491ACFULL, 0xA8C5613F29E074DBULL, 0x517A9E48C32D6B05ULL,
    0xE6284F1A7B93C5D1ULL, 0x79D3B06C54A8E12FULL, 0x24B7E5819F306C4BULL, 0x9F402C7D68E13A97ULL,
    0x468E13A5D27B90FDULL, 0xD1A578C24E963B85ULL, 0x6C39E4B081F72D53ULL, 0xB8F2069D35C4A17BULL,
    0x1D748A36E950C2BFULL, 0x842B5E917C63F04DULL, 0xE95C317A2B8046F3ULL, 0x5386D40F9E27B1C9ULL,
    0xC71A92E8453D6807ULL, 0x3A6F4B15D08E92C1ULL, 0xA2D8705C9413E6BFULL, 0x7591C6E3B84A02D7ULL,
    0x2E4B839F60D5A713ULL, 0x98C0174A3F6E25B9ULL, 0x41F569D28C0B37E5ULL, 0xD63E28B751A94C0FULL,
    0x69A7501CE482F3DBULL, 0xB319E4720F6D85A1ULL, 0x1862C93B75E0A4F7ULL, 0x8F0D47A6329B51CDULL,
    0xE57182C9B4063DF3ULL, 0x5E24A8179D3C6B09ULL, 0xC1983F640A7E52D1ULL, 0x34C760E28F15B94BULL,
    0xA93E158D46B072CFULL, 0x7285D903E1C4A6B5ULL, 0x2B5094E7683F1D83ULL, 0x94A63B1DC5708E2FULL,
    0x4DC178692E9B35A7ULL, 0xD82F41B3706E9C51ULL, 0x67E3A0589B14D2CFULL, 0xBC4916E235F80A73ULL,
    0x13A85C70E62D94BFULL, 0x8A1E73954B0C62FDULL, 0xE065B841D7392AC5ULL, 0x593C02AF84E176DBULL};

} // namespace detail::mphf

// ─── PTHash Minimal Perfect Hash Function ─────────────────────────────────────

/// \brief Partitioned/Skewed Pilot-Table Minimal Perfect Hash Function (Pibiri & Trani, SIGIR
/// 2021).
template <typename Key, typename Hash = std::hash<Key>> class PTHash {
public:
    using key_type = Key;
    using hasher_type = Hash;

    PTHash() = default;

    /// \brief Builds the minimal perfect hash function in O(N) expected time.
    template <std::forward_iterator It> PTHash(It first, It last, MPHFConfig config = {}) {
        build(first, last, config);
    }

    /// \brief Evaluates the hash function: maps key to [0, N-1] with zero collisions.
    [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
        if (num_keys_ <= 1U) {
            return 0U;
        }
        const auto h = detail::mphf::hash_key_128(key, seed_, hasher_);
        const std::size_t b = bucketer_.bucket(h.h1);
        const std::uint64_t pilot =
            std::visit([b, dense = bucketer_.num_dense_buckets](
                           const auto& enc) noexcept { return enc.access(b, dense); },
                       pilots_);
        const std::uint64_t hp = detail::mphf::mix64(pilot ^ seed_);
        const std::size_t slot = detail::mphf::compute_pthash_slot(h.h2, hp, table_size_);
        if (slot < num_keys_) [[likely]] {
            return slot;
        }
        return static_cast<std::size_t>(free_slots_.at(slot - num_keys_));
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return num_keys_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        const std::size_t pilot_bytes =
            std::visit([](const auto& enc) noexcept { return enc.heap_bytes(); }, pilots_);
        return sizeof(*this) + pilot_bytes + free_slots_.heap_bytes();
    }

    [[nodiscard]] double bits_per_key() const noexcept {
        if (num_keys_ == 0U) {
            return 0.0;
        }
        return (static_cast<double>(size_in_bytes()) * 8.0) / static_cast<double>(num_keys_);
    }

    /// \brief Serializes the minimal perfect hash function into a binary stream.
    void serialize(std::ostream& os) const {
        constexpr std::uint32_t kMagic = 0x54504741U; // "AGPT"
        constexpr std::uint32_t kVersion = 1U;
        detail::mphf::write_u32_le(os, kMagic);
        detail::mphf::write_u32_le(os, kVersion);
        detail::mphf::write_u8(os, static_cast<std::uint8_t>(pilots_.index()));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(num_keys_));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(table_size_));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(bucketer_.num_buckets));
        detail::mphf::write_u64_le(os, seed_);

        if (num_keys_ <= 1U) {
            return;
        }

        std::visit([&os](const auto& enc) { enc.serialize(os); }, pilots_);
        free_slots_.serialize(os);
    }

    /// \brief Deserializes a previously serialized PTHash from a binary stream (strong exception
    /// safety).
    void deserialize(std::istream& is) {
        constexpr std::uint32_t kMagic = 0x54504741U;
        constexpr std::uint32_t kVersion = 1U;
        const std::uint32_t magic = detail::mphf::read_u32_le(is);
        const std::uint32_t version = detail::mphf::read_u32_le(is);
        if (magic != kMagic || version != kVersion) {
            throw std::runtime_error("PTHash deserialization failed: invalid header magic/version");
        }
        const std::uint8_t enc_idx = detail::mphf::read_u8(is);
        if (enc_idx >= std::variant_size_v<detail::mphf::PilotStorage>) {
            throw std::runtime_error("PTHash deserialization failed: unknown encoder kind");
        }

        PTHash tmp;
        tmp.num_keys_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.table_size_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        const std::size_t num_buckets = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.seed_ = detail::mphf::read_u64_le(is);
        tmp.bucketer_.init(num_buckets);

        if (tmp.table_size_ < tmp.num_keys_) {
            throw std::runtime_error("PTHash deserialization failed: table_size < num_keys");
        }

        if (tmp.num_keys_ <= 1U) {
            if (tmp.table_size_ != tmp.num_keys_ || num_buckets != 0U) {
                throw std::runtime_error(
                    "PTHash deserialization failed: invalid metadata for empty/singleton table");
            }
            *this = std::move(tmp);
            return;
        }

        if (num_buckets == 0U) {
            throw std::runtime_error("PTHash deserialization failed: zero buckets for n > 1");
        }

        if (enc_idx == 0U) {
            tmp.pilots_.template emplace<detail::mphf::CompactDualPilots>();
        } else if (enc_idx == 1U) {
            tmp.pilots_.template emplace<detail::mphf::DictionaryDualPilots>();
        } else {
            tmp.pilots_.template emplace<detail::mphf::EliasFanoPilots>();
        }

        std::visit([&is, dense = tmp.bucketer_.num_dense_buckets,
                    sparse = tmp.bucketer_.num_sparse_buckets](
                       auto& enc) { enc.deserialize(is, dense, sparse); },
                   tmp.pilots_);

        tmp.free_slots_.deserialize(is);
        const std::size_t expected_free = tmp.table_size_ - tmp.num_keys_;
        if (tmp.free_slots_.size() != expected_free) {
            throw std::runtime_error("PTHash deserialization failed: free_slots size mismatch");
        }
        // CompactEliasFano::deserialize verifies monotonicity, so checking the last entry bounds
        // all entries
        if (expected_free > 0U && tmp.free_slots_.at(expected_free - 1U) >= tmp.num_keys_) {
            throw std::runtime_error(
                "PTHash deserialization failed: free_slots entry out of [0, N-1] range");
        }

        *this = std::move(tmp);
    }

private:
    static constexpr std::size_t kMaxBuildAttempts = 32U;
    static constexpr std::uint32_t kMaxPilot = 1U << 22U;
    static constexpr std::size_t kSmallBucketScanThreshold = 16U;

    [[nodiscard]] static bool
    has_intra_bucket_collision(const std::vector<std::uint32_t>& bucket_sizes,
                               const std::vector<std::size_t>& bucket_offsets,
                               std::vector<std::uint64_t>& h2_buf) {
        const std::size_t num_buckets = bucket_sizes.size();
        for (std::size_t b = 0U; b < num_buckets; ++b) {
            const std::size_t sz = bucket_sizes[b];
            if (sz < 2U) {
                continue;
            }
            std::uint64_t* slice = h2_buf.data() + bucket_offsets[b];
            if (sz <= kSmallBucketScanThreshold) {
                for (std::size_t i = 0U; i < sz; ++i) {
                    for (std::size_t j = i + 1U; j < sz; ++j) {
                        if (slice[i] == slice[j]) {
                            return true;
                        }
                    }
                }
            } else {
                std::sort(slice, slice + sz);
                if (std::adjacent_find(slice, slice + sz) != slice + sz) {
                    return true;
                }
            }
        }
        return false;
    }

    static void order_buckets_descending(const std::vector<std::uint32_t>& bucket_sizes,
                                         std::uint32_t max_bucket_size,
                                         std::vector<std::size_t>& order) {
        std::vector<std::size_t> size_hist(static_cast<std::size_t>(max_bucket_size) + 1U, 0U);
        for (const std::uint32_t sz : bucket_sizes) {
            ++size_hist[sz];
        }
        std::size_t pos = 0U;
        for (std::size_t sz = max_bucket_size; sz >= 1U; --sz) {
            const std::size_t cnt = size_hist[sz];
            size_hist[sz] = pos;
            pos += cnt;
        }
        order.resize(pos);
        for (std::size_t b = 0U; b < bucket_sizes.size(); ++b) {
            const std::uint32_t sz = bucket_sizes[b];
            if (sz > 0U) {
                order[size_hist[sz]++] = b;
            }
        }
    }

    [[nodiscard]] static bool search_pilots(
        const std::vector<std::size_t>& order, const std::vector<std::uint32_t>& bucket_sizes,
        const std::vector<std::size_t>& bucket_offsets, const std::vector<std::uint64_t>& h2_buf,
        std::size_t m_prime, std::uint64_t trial_seed, std::uint32_t max_bucket_size,
        std::vector<std::uint64_t>& taken, std::vector<std::uint32_t>& pilots) {
        std::fill(taken.begin(), taken.end(), 0ULL);
        std::fill(pilots.begin(), pilots.end(), 0U);
        std::vector<std::size_t> placed_slots(max_bucket_size);

        auto is_taken = [&](std::size_t slot) noexcept -> bool {
            return ((taken[slot >> 6U] >> (slot & 63U)) & 1ULL) != 0ULL;
        };
        auto set_taken = [&](std::size_t slot) noexcept {
            taken[slot >> 6U] |= (1ULL << (slot & 63U));
        };
        auto clear_taken = [&](std::size_t slot) noexcept {
            taken[slot >> 6U] &= ~(1ULL << (slot & 63U));
        };

        for (const std::size_t b : order) {
            const std::size_t sz = bucket_sizes[b];
            const std::uint64_t* keys_h2 = h2_buf.data() + bucket_offsets[b];
            bool found = false;

            if (sz == 1U) {
                const std::uint64_t h2 = keys_h2[0];
                for (std::uint32_t k = 0U; k < kMaxPilot; ++k) {
                    const std::uint64_t hp =
                        detail::mphf::mix64(static_cast<std::uint64_t>(k) ^ trial_seed);
                    const std::size_t slot = detail::mphf::compute_pthash_slot(h2, hp, m_prime);
                    if (!is_taken(slot)) {
                        set_taken(slot);
                        pilots[b] = k;
                        found = true;
                        break;
                    }
                }
            } else {
                for (std::uint32_t k = 0U; k < kMaxPilot; ++k) {
                    const std::uint64_t hp =
                        detail::mphf::mix64(static_cast<std::uint64_t>(k) ^ trial_seed);
                    std::size_t placed = 0U;
                    bool ok = true;
                    for (std::size_t j = 0U; j < sz; ++j) {
                        const std::size_t slot =
                            detail::mphf::compute_pthash_slot(keys_h2[j], hp, m_prime);
                        if (is_taken(slot)) {
                            ok = false;
                            break;
                        }
                        set_taken(slot);
                        placed_slots[placed++] = slot;
                    }
                    if (ok) {
                        pilots[b] = k;
                        found = true;
                        break;
                    }
                    for (std::size_t j = 0U; j < placed; ++j) {
                        clear_taken(placed_slots[j]);
                    }
                }
            }

            if (!found) {
                return false;
            }
        }
        return true;
    }

    void build_free_slots(const std::vector<std::uint64_t>& taken, std::size_t n,
                          std::size_t m_prime) {
        if (m_prime <= n) {
            free_slots_.clear();
            return;
        }
        auto is_taken = [&](std::size_t slot) noexcept -> bool {
            return ((taken[slot >> 6U] >> (slot & 63U)) & 1ULL) != 0ULL;
        };

        std::vector<std::uint64_t> free_raw(m_prime - n, 0ULL);
        std::size_t free_cursor = 0U;
        std::uint64_t last_val = 0ULL;
        for (std::size_t j = n; j < m_prime; ++j) {
            if (is_taken(j)) {
                while (is_taken(free_cursor)) {
                    ++free_cursor;
                }
                free_raw[j - n] = static_cast<std::uint64_t>(free_cursor);
                last_val = static_cast<std::uint64_t>(free_cursor);
                ++free_cursor;
            } else {
                free_raw[j - n] = last_val;
            }
        }
        free_slots_.build(std::span<const std::uint64_t>{free_raw});
    }

    template <std::forward_iterator It> void build(It first, It last, MPHFConfig config) {
        if (!std::isfinite(config.bits_per_key) || config.bits_per_key <= 0.0) {
            throw std::invalid_argument("MPHFConfig::bits_per_key must be finite and positive");
        }

        pilots_.template emplace<detail::mphf::DictionaryDualPilots>();
        free_slots_.clear();

        const std::size_t n = static_cast<std::size_t>(std::distance(first, last));
        num_keys_ = n;
        seed_ = config.seed;
        table_size_ = n;
        bucketer_.init(0U);

        if (n <= 1U) {
            return;
        }

        const auto sched = detail::mphf::PTHashSchedule::from_bits_per_key(config.bits_per_key, n);
        const std::size_t num_buckets = std::max<std::size_t>(
            1U, static_cast<std::size_t>(std::ceil(static_cast<double>(n) / sched.lambda)));
        std::size_t m_prime = std::max<std::size_t>(
            n, static_cast<std::size_t>(std::ceil(static_cast<double>(n) / sched.alpha)));
        if (n < 64U && m_prime == n) {
            m_prime = n + 1U;
        }

        bucketer_.init(num_buckets);
        table_size_ = m_prime;

        std::vector<std::uint32_t> bucket_sizes(num_buckets, 0U);
        std::vector<std::size_t> bucket_offsets(num_buckets + 1U, 0U);
        std::vector<std::size_t> cursor(num_buckets, 0U);
        std::vector<std::uint64_t> h2_buf(n);
        std::vector<std::size_t> order;
        std::vector<std::uint32_t> pilots(num_buckets, 0U);
        std::vector<std::uint64_t> taken((m_prime + 63U) / 64U, 0ULL);

        std::size_t h2_collision_attempts = 0U;

        for (std::size_t attempt = 0U; attempt < kMaxBuildAttempts; ++attempt) {
            const std::uint64_t trial_seed =
                (attempt == 0U) ? config.seed : detail::mphf::mix64(config.seed + attempt);

            std::fill(bucket_sizes.begin(), bucket_sizes.end(), 0U);
            for (It it = first; it != last; ++it) {
                const auto h = detail::mphf::hash_key_128(*it, trial_seed, hasher_);
                ++bucket_sizes[bucketer_.bucket(h.h1)];
            }

            std::size_t prefix = 0U;
            std::uint32_t max_bucket_size = 0U;
            for (std::size_t b = 0U; b < num_buckets; ++b) {
                bucket_offsets[b] = prefix;
                cursor[b] = prefix;
                prefix += bucket_sizes[b];
                max_bucket_size = std::max(max_bucket_size, bucket_sizes[b]);
            }
            bucket_offsets[num_buckets] = prefix;

            for (It it = first; it != last; ++it) {
                const auto h = detail::mphf::hash_key_128(*it, trial_seed, hasher_);
                const std::size_t b = bucketer_.bucket(h.h1);
                h2_buf[cursor[b]++] = h.h2;
            }

            if (has_intra_bucket_collision(bucket_sizes, bucket_offsets, h2_buf)) {
                ++h2_collision_attempts;
                if (h2_collision_attempts >= 2U) {
                    throw std::invalid_argument(
                        "Duplicate keys (or colliding custom hashes) detected in PTHash input");
                }
                continue;
            }

            order_buckets_descending(bucket_sizes, max_bucket_size, order);
            if (!search_pilots(order, bucket_sizes, bucket_offsets, h2_buf, m_prime, trial_seed,
                               max_bucket_size, taken, pilots)) {
                continue;
            }

            build_free_slots(taken, n, m_prime);
            seed_ = trial_seed;
            encode_pilots(pilots, sched.encoder_index);
            return;
        }

        throw std::runtime_error("PTHash construction failed to converge within max attempts");
    }

    void encode_pilots(const std::vector<std::uint32_t>& pilots, std::uint8_t encoder_index) {
        const std::size_t m = pilots.size();
        const std::size_t m_dense = bucketer_.num_dense_buckets;
        const std::span<const std::uint32_t> front(pilots.data(), m_dense);
        const std::span<const std::uint32_t> back(pilots.data() + m_dense, m - m_dense);

        if (encoder_index == 0U) {
            auto& cc = pilots_.template emplace<detail::mphf::CompactDualPilots>();
            cc.front.build(front);
            cc.back.build(back);
            if (num_keys_ >= 10000U &&
                bits_per_key() > detail::mphf::PTHashSchedule::kMaxTargetBpk) {
                auto& dd = pilots_.template emplace<detail::mphf::DictionaryDualPilots>();
                dd.front.build(front);
                dd.back.build(back);
            }
        } else if (encoder_index == 1U) {
            auto& dd = pilots_.template emplace<detail::mphf::DictionaryDualPilots>();
            dd.front.build(front);
            dd.back.build(back);
        } else {
            auto& ef = pilots_.template emplace<detail::mphf::EliasFanoPilots>();
            std::vector<std::uint64_t> prefix(m + 1U, 0ULL);
            for (std::size_t i = 0U; i < m; ++i) {
                prefix[i + 1U] = prefix[i] + static_cast<std::uint64_t>(pilots[i]);
            }
            ef.prefix_sums.build(std::span<const std::uint64_t>{prefix});
        }
    }

    std::size_t num_keys_{0U};
    std::size_t table_size_{0U};
    std::uint64_t seed_{0ULL};
    detail::mphf::SkewBucketer bucketer_{};
    detail::mphf::PilotStorage pilots_{detail::mphf::DictionaryDualPilots{}};
    detail::mphf::CompactEliasFano free_slots_;
    [[no_unique_address]] Hash hasher_{};
};

// ─── RecSplit Minimal Perfect Hash Function ───────────────────────────────────

/// \brief Recursive Splitting Minimal Perfect Hash Function (Esposito, Graf & Vigna, ALENEX 2020).
template <typename Key, typename Hash = std::hash<Key>> class RecSplit {
public:
    using key_type = Key;
    using hasher_type = Hash;

    RecSplit() = default;

    /// \brief Builds a RecSplit minimal perfect hash function in O(N) expected time.
    /// \param first Forward iterator to beginning of unique key sequence.
    /// \param last Forward iterator to end of key sequence.
    /// \param leaf_size Target leaf bijection size (1..24, default 8 -> ~1.8-2.0 bits/key).
    /// \param bucket_size Target average first-level bucket size (1..2048, default 100).
    /// \param seed Initial 64-bit hash seed.
    template <std::forward_iterator It>
    RecSplit(It first, It last, std::size_t leaf_size = 8U, std::size_t bucket_size = 100U,
             std::uint64_t seed = 13374242ULL) {
        build(first, last, leaf_size, bucket_size, seed);
    }

    /// \brief Evaluates the minimal perfect hash function in O(1) expected time (noexcept, zero
    /// alloc).
    [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
        if (num_keys_ <= 1U) {
            return 0U;
        }

        const auto h = detail::mphf::hash_key_128(key, seed_, hasher_);
        const std::size_t bucket_id =
            static_cast<std::size_t>(detail::mphf::fastrange64(h.h1, num_buckets_));
        auto [cum_keys, cum_keys_next] = ef_keys_.at_pair(bucket_id);
        std::size_t m = static_cast<std::size_t>(cum_keys_next - cum_keys);

        if (m <= 1U) {
            return (m == 0U) ? 0U : static_cast<std::size_t>(cum_keys);
        }

        const std::size_t bit_pos = static_cast<std::size_t>(ef_bits_.at(bucket_id));
        const auto& memo = memo_->entries;
        detail::mphf::RiceReader reader(descriptors_.words(), bit_pos, bit_pos + memo[m].skip_bits);

        std::size_t level = 0U;
        const std::uint64_t h2 = h.h2;

        while (m > upper_aggr_) {
            const std::uint64_t d = reader.read_next(memo[m].golomb_param);
            const std::uint64_t hmod = detail::mphf::fastrange64(
                detail::mphf::mix64(h2 + d + detail::mphf::kRecSplitStartSeeds[level]), m);
            const std::size_t split = upper_aggr_ * (((m / 2U) + upper_aggr_ - 1U) / upper_aggr_);
            if (hmod < split) {
                m = split;
            } else {
                reader.skip_subtree(memo[split].skip_nodes, memo[split].skip_bits);
                m -= split;
                cum_keys += split;
            }
            ++level;
        }

        if (m > lower_aggr_) {
            const std::uint64_t d = reader.read_next(memo[m].golomb_param);
            const std::size_t part = static_cast<std::size_t>(
                detail::mphf::fastrange64(
                    detail::mphf::mix64(h2 + d + detail::mphf::kRecSplitStartSeeds[level]), m) /
                lower_aggr_);
            m = std::min(lower_aggr_, m - part * lower_aggr_);
            cum_keys += part * lower_aggr_;
            if (part > 0U) {
                reader.skip_subtree(static_cast<std::size_t>(memo[lower_aggr_].skip_nodes) * part,
                                    static_cast<std::size_t>(memo[lower_aggr_].skip_bits) * part);
            }
            ++level;
        }

        if (m > leaf_size_) {
            const std::uint64_t d = reader.read_next(memo[m].golomb_param);
            const std::size_t part = static_cast<std::size_t>(
                detail::mphf::fastrange64(
                    detail::mphf::mix64(h2 + d + detail::mphf::kRecSplitStartSeeds[level]), m) /
                leaf_size_);
            m = std::min(leaf_size_, m - part * leaf_size_);
            cum_keys += part * leaf_size_;
            if (part > 0U) {
                reader.skip_subtree(static_cast<std::size_t>(memo[leaf_size_].skip_nodes) * part,
                                    static_cast<std::size_t>(memo[leaf_size_].skip_bits) * part);
            }
            ++level;
        }

        if (m <= 1U) {
            return static_cast<std::size_t>(cum_keys);
        }

        const std::uint64_t b = reader.read_next(memo[m].golomb_param);
        const std::size_t leaf_offset = static_cast<std::size_t>(detail::mphf::fastrange64(
            detail::mphf::mix64(h2 + b + detail::mphf::kRecSplitStartSeeds[level]), m));
        return static_cast<std::size_t>(cum_keys) + leaf_offset;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return num_keys_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return sizeof(*this) + ef_keys_.heap_bytes() + ef_bits_.heap_bytes() +
               descriptors_.heap_bytes();
    }

    [[nodiscard]] double bits_per_key() const noexcept {
        if (num_keys_ == 0U) {
            return 0.0;
        }
        return (static_cast<double>(size_in_bytes()) * 8.0) / static_cast<double>(num_keys_);
    }

    /// \brief Serializes the RecSplit structure into a binary stream.
    void serialize(std::ostream& os) const {
        constexpr std::uint32_t kMagic = 0x53524741U; // "AGRS"
        constexpr std::uint32_t kVersion = 1U;
        detail::mphf::write_u32_le(os, kMagic);
        detail::mphf::write_u32_le(os, kVersion);
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(num_keys_));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(num_buckets_));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(leaf_size_));
        detail::mphf::write_u64_le(os, static_cast<std::uint64_t>(bucket_size_));
        detail::mphf::write_u64_le(os, seed_);

        if (num_keys_ <= 1U) {
            return;
        }

        ef_keys_.serialize(os);
        ef_bits_.serialize(os);
        descriptors_.serialize(os);
    }

    /// \brief Deserializes a previously serialized RecSplit from a binary stream (strong exception
    /// safety).
    void deserialize(std::istream& is) {
        constexpr std::uint32_t kMagic = 0x53524741U;
        constexpr std::uint32_t kVersion = 1U;
        const std::uint32_t magic = detail::mphf::read_u32_le(is);
        const std::uint32_t version = detail::mphf::read_u32_le(is);
        if (magic != kMagic || version != kVersion) {
            throw std::runtime_error(
                "RecSplit deserialization failed: invalid header magic/version");
        }

        RecSplit tmp;
        tmp.num_keys_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.num_buckets_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.leaf_size_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.bucket_size_ = static_cast<std::size_t>(detail::mphf::read_u64_le(is));
        tmp.seed_ = detail::mphf::read_u64_le(is);

        if (tmp.leaf_size_ < 1U || tmp.leaf_size_ > detail::mphf::RecSplitMemo::kMaxLeafSize ||
            tmp.bucket_size_ == 0U ||
            tmp.bucket_size_ > detail::mphf::RecSplitMemo::kMaxConfigurableBucketSize) {
            throw std::runtime_error("RecSplit deserialization failed: invalid leaf/bucket size");
        }

        tmp.memo_ = &detail::mphf::get_recsplit_memo(tmp.leaf_size_);
        tmp.lower_aggr_ = tmp.memo_->lower_aggr;
        tmp.upper_aggr_ = tmp.memo_->upper_aggr;

        if (tmp.num_keys_ <= 1U) {
            if (tmp.num_buckets_ != 0U) {
                throw std::runtime_error(
                    "RecSplit deserialization failed: non-zero buckets for empty/singleton");
            }
            *this = std::move(tmp);
            return;
        }

        if (tmp.num_buckets_ == 0U) {
            throw std::runtime_error("RecSplit deserialization failed: zero buckets for n > 1");
        }

        tmp.ef_keys_.deserialize(is);
        tmp.ef_bits_.deserialize(is);
        tmp.descriptors_.deserialize(is);

        if (tmp.ef_keys_.size() != tmp.num_buckets_ + 1U ||
            tmp.ef_bits_.size() != tmp.num_buckets_ + 1U) {
            throw std::runtime_error(
                "RecSplit deserialization failed: Elias-Fano bucket metadata length mismatch");
        }
        if (tmp.ef_keys_.at(0U) != 0ULL || tmp.ef_keys_.at(tmp.num_buckets_) != tmp.num_keys_ ||
            tmp.ef_bits_.at(0U) != 0ULL ||
            tmp.ef_bits_.at(tmp.num_buckets_) > tmp.descriptors_.bit_count()) {
            throw std::runtime_error(
                "RecSplit deserialization failed: Elias-Fano bucket boundary invariant violated");
        }

        const auto& memo = tmp.memo_->entries;
        for (std::size_t b = 0U; b < tmp.num_buckets_; ++b) {
            const auto [k0, k1] = tmp.ef_keys_.at_pair(b);
            const auto [p0, p1] = tmp.ef_bits_.at_pair(b);
            if (k1 < k0 || p1 < p0 ||
                (k1 - k0) >=
                    static_cast<std::uint64_t>(detail::mphf::RecSplitMemo::kMaxBucketSize)) {
                throw std::runtime_error(
                    "RecSplit deserialization failed: bucket size exceeds maximum bound");
            }
            const std::size_t m = static_cast<std::size_t>(k1 - k0);
            const std::size_t req_fixed = memo[m].skip_bits;
            const std::size_t req_nodes = memo[m].skip_nodes;
            const std::uint64_t slice_bits = p1 - p0;
            if (slice_bits < static_cast<std::uint64_t>(req_fixed + req_nodes)) {
                throw std::runtime_error(
                    "RecSplit deserialization failed: bucket bitstream shorter than minimum");
            }
            if (req_nodes > 0U) {
                const std::size_t unary_begin = static_cast<std::size_t>(p0) + req_fixed;
                const std::size_t unary_end = static_cast<std::size_t>(p1);
                if (tmp.descriptors_.count_ones_range(unary_begin, unary_end) != req_nodes ||
                    !tmp.descriptors_.get_bit(unary_end - 1U)) {
                    throw std::runtime_error(
                        "RecSplit deserialization failed: malformed unary codewords in bucket");
                }
            }
        }

        *this = std::move(tmp);
    }

private:
    static constexpr std::size_t kMaxBuildAttempts = 32U;

    template <std::forward_iterator It>
    void build(It first, It last, std::size_t leaf_size, std::size_t bucket_size,
               std::uint64_t seed) {
        if (leaf_size < 1U || leaf_size > detail::mphf::RecSplitMemo::kMaxLeafSize) {
            throw std::invalid_argument("RecSplit leaf_size must be in [1, 24]");
        }
        if (bucket_size == 0U ||
            bucket_size > detail::mphf::RecSplitMemo::kMaxConfigurableBucketSize) {
            throw std::invalid_argument("RecSplit bucket_size must be in [1, 2048]");
        }

        ef_keys_.clear();
        ef_bits_.clear();
        descriptors_.clear();

        leaf_size_ = leaf_size;
        bucket_size_ = bucket_size;
        memo_ = &detail::mphf::get_recsplit_memo(leaf_size);
        lower_aggr_ = memo_->lower_aggr;
        upper_aggr_ = memo_->upper_aggr;

        const std::size_t n = static_cast<std::size_t>(std::distance(first, last));
        num_keys_ = n;
        num_buckets_ = 0U;
        seed_ = seed;

        if (n <= 1U) {
            return;
        }

        const std::size_t nbuckets =
            std::max<std::size_t>(1U, (n + bucket_size - 1U) / bucket_size);
        std::vector<std::uint32_t> bucket_sizes(nbuckets, 0U);
        std::vector<std::size_t> bucket_offsets(nbuckets + 1U, 0U);
        std::vector<std::size_t> cursor(nbuckets, 0U);
        std::vector<std::uint64_t> h2_buf(n);

        std::size_t h2_collision_attempts = 0U;

        for (std::size_t attempt = 0U; attempt < kMaxBuildAttempts; ++attempt) {
            const std::uint64_t trial_seed =
                (attempt == 0U) ? seed : detail::mphf::mix64(seed + attempt);

            std::fill(bucket_sizes.begin(), bucket_sizes.end(), 0U);
            for (It it = first; it != last; ++it) {
                const auto h = detail::mphf::hash_key_128(*it, trial_seed, hasher_);
                const std::size_t b =
                    static_cast<std::size_t>(detail::mphf::fastrange64(h.h1, nbuckets));
                ++bucket_sizes[b];
            }

            std::size_t prefix = 0U;
            bool bucket_overflow = false;
            std::size_t max_b_size = 0U;
            for (std::size_t b = 0U; b < nbuckets; ++b) {
                bucket_offsets[b] = prefix;
                cursor[b] = prefix;
                prefix += bucket_sizes[b];
                if (bucket_sizes[b] >= detail::mphf::RecSplitMemo::kMaxBucketSize) {
                    bucket_overflow = true;
                }
                max_b_size = std::max<std::size_t>(max_b_size, bucket_sizes[b]);
            }
            bucket_offsets[nbuckets] = prefix;

            if (bucket_overflow) {
                continue;
            }

            for (It it = first; it != last; ++it) {
                const auto h = detail::mphf::hash_key_128(*it, trial_seed, hasher_);
                const std::size_t b =
                    static_cast<std::size_t>(detail::mphf::fastrange64(h.h1, nbuckets));
                h2_buf[cursor[b]++] = h.h2;
            }

            bool has_h2_collision = false;
            for (std::size_t b = 0U; b < nbuckets; ++b) {
                const std::size_t sz = bucket_sizes[b];
                if (sz < 2U) {
                    continue;
                }
                std::uint64_t* slice = h2_buf.data() + bucket_offsets[b];
                std::sort(slice, slice + sz);
                if (std::adjacent_find(slice, slice + sz) != slice + sz) {
                    has_h2_collision = true;
                    break;
                }
            }
            if (has_h2_collision) {
                ++h2_collision_attempts;
                if (h2_collision_attempts >= 2U) {
                    throw std::invalid_argument(
                        "Duplicate keys (or colliding custom hashes) detected in RecSplit input");
                }
                continue;
            }

            detail::mphf::RiceBitVectorBuilder builder;
            builder.reserve_bits(static_cast<std::size_t>(static_cast<double>(n) * 1.8));
            std::vector<std::uint64_t> cum_keys(nbuckets + 1U, 0ULL);
            std::vector<std::uint64_t> bit_pos(nbuckets + 1U, 0ULL);
            std::vector<std::uint64_t> temp(max_b_size);
            std::vector<std::uint32_t> unary;
            unary.reserve(max_b_size);

            for (std::size_t b = 0U; b < nbuckets; ++b) {
                const std::size_t m = bucket_sizes[b];
                if (m > 1U) {
                    unary.clear();
                    rec_split_node(h2_buf.data() + bucket_offsets[b], temp.data(), m, builder,
                                   unary, 0U);
                    builder.append_unary_all(std::span<const std::uint32_t>{unary});
                }
                cum_keys[b + 1U] = cum_keys[b] + m;
                bit_pos[b + 1U] = builder.bit_length();
            }

            num_buckets_ = nbuckets;
            seed_ = trial_seed;
            ef_keys_.build(std::span<const std::uint64_t>{cum_keys});
            ef_bits_.build(std::span<const std::uint64_t>{bit_pos});
            builder.finalize_into(descriptors_);
            return;
        }

        throw std::runtime_error("RecSplit construction failed (bucket overflow or seed retries)");
    }

    void solve_leaf_bijection(const std::uint64_t* keys, std::size_t m, std::uint64_t seed0,
                              unsigned gp, detail::mphf::RiceBitVectorBuilder& builder,
                              std::vector<std::uint32_t>& unary) const {
        const std::uint32_t target_mask = (1U << m) - 1U;
        std::uint64_t x = seed0;
        for (;;) {
            std::uint32_t mask = 0U;
            bool collision = false;
            for (std::size_t i = 0U; i < m; ++i) {
                const std::uint32_t bit = 1U << static_cast<unsigned>(detail::mphf::fastrange64(
                                              detail::mphf::mix64(keys[i] + x), m));
                if ((mask & bit) != 0U) {
                    collision = true;
                    break;
                }
                mask |= bit;
            }
            if (!collision && mask == target_mask) {
                break;
            }
            ++x;
        }
        const std::uint64_t d = x - seed0;
        builder.append_fixed(d, gp);
        unary.push_back(static_cast<std::uint32_t>(d >> gp));
    }

    void solve_binary_split(std::uint64_t* keys, std::uint64_t* temp, std::size_t m,
                            std::uint64_t seed0, unsigned gp,
                            detail::mphf::RiceBitVectorBuilder& builder,
                            std::vector<std::uint32_t>& unary, std::size_t level) const {
        const std::size_t split = upper_aggr_ * (((m / 2U) + upper_aggr_ - 1U) / upper_aggr_);
        const std::size_t right_target = m - split;
        std::uint64_t x = seed0;
        for (;;) {
            std::size_t left_cnt = 0U;
            std::size_t right_cnt = 0U;
            bool ok = true;
            for (std::size_t i = 0U; i < m; ++i) {
                if (detail::mphf::fastrange64(detail::mphf::mix64(keys[i] + x), m) < split) {
                    if (++left_cnt > split) {
                        ok = false;
                        break;
                    }
                } else {
                    if (++right_cnt > right_target) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && left_cnt == split) {
                break;
            }
            ++x;
        }

        std::size_t left_pos = 0U;
        std::size_t right_pos = split;
        for (std::size_t i = 0U; i < m; ++i) {
            const std::uint64_t val = keys[i];
            if (detail::mphf::fastrange64(detail::mphf::mix64(val + x), m) < split) {
                temp[left_pos++] = val;
            } else {
                temp[right_pos++] = val;
            }
        }
        std::memcpy(keys, temp, m * sizeof(std::uint64_t));

        const std::uint64_t d = x - seed0;
        builder.append_fixed(d, gp);
        unary.push_back(static_cast<std::uint32_t>(d >> gp));

        rec_split_node(keys, temp, split, builder, unary, level + 1U);
        rec_split_node(keys + split, temp, m - split, builder, unary, level + 1U);
    }

    void solve_multiway_split(std::uint64_t* keys, std::uint64_t* temp, std::size_t m,
                              std::uint64_t seed0, unsigned gp,
                              detail::mphf::RiceBitVectorBuilder& builder,
                              std::vector<std::uint32_t>& unary, std::size_t level) const {
        const std::size_t unit = (m > lower_aggr_) ? lower_aggr_ : leaf_size_;
        const std::size_t fanout = (m + unit - 1U) / unit;
        const std::size_t last_target = m - (fanout - 1U) * unit;

        std::array<std::size_t, 16U> counts{};
        std::array<std::size_t, 16U> targets{};
        assert(fanout <= targets.size());
        for (std::size_t p = 0U; p + 1U < fanout; ++p) {
            targets[p] = unit;
        }
        targets[fanout - 1U] = last_target;

        std::uint64_t x = seed0;
        for (;;) {
            for (std::size_t p = 0U; p < fanout; ++p) {
                counts[p] = 0U;
            }
            bool ok = true;
            for (std::size_t i = 0U; i < m; ++i) {
                const std::size_t part = static_cast<std::size_t>(
                    detail::mphf::fastrange64(detail::mphf::mix64(keys[i] + x), m) / unit);
                if (++counts[part] > targets[part]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                break;
            }
            ++x;
        }

        std::array<std::size_t, 16U> offsets{};
        for (std::size_t p = 0U; p < fanout; ++p) {
            offsets[p] = p * unit;
        }
        for (std::size_t i = 0U; i < m; ++i) {
            const std::uint64_t val = keys[i];
            const std::size_t part = static_cast<std::size_t>(
                detail::mphf::fastrange64(detail::mphf::mix64(val + x), m) / unit);
            temp[offsets[part]++] = val;
        }
        std::memcpy(keys, temp, m * sizeof(std::uint64_t));

        const std::uint64_t d = x - seed0;
        builder.append_fixed(d, gp);
        unary.push_back(static_cast<std::uint32_t>(d >> gp));

        for (std::size_t p = 0U; p < fanout; ++p) {
            rec_split_node(keys + (p * unit), temp, targets[p], builder, unary, level + 1U);
        }
    }

    void rec_split_node(std::uint64_t* keys, std::uint64_t* temp, std::size_t m,
                        detail::mphf::RiceBitVectorBuilder& builder,
                        std::vector<std::uint32_t>& unary, std::size_t level) const {
        if (m <= 1U) {
            return;
        }
        assert(level < detail::mphf::kRecSplitStartSeeds.size());
        const std::uint64_t seed0 = detail::mphf::kRecSplitStartSeeds[level];
        const unsigned gp = memo_->entries[m].golomb_param;

        if (m <= leaf_size_) {
            solve_leaf_bijection(keys, m, seed0, gp, builder, unary);
        } else if (m > upper_aggr_) {
            solve_binary_split(keys, temp, m, seed0, gp, builder, unary, level);
        } else {
            solve_multiway_split(keys, temp, m, seed0, gp, builder, unary, level);
        }
    }

    std::size_t num_keys_{0U};
    std::size_t num_buckets_{0U};
    std::size_t leaf_size_{8U};
    std::size_t bucket_size_{100U};
    std::size_t lower_aggr_{32U};
    std::size_t upper_aggr_{96U};
    std::uint64_t seed_{0ULL};
    const detail::mphf::RecSplitMemo* memo_{nullptr};

    detail::mphf::CompactEliasFano ef_keys_;
    detail::mphf::CompactEliasFano ef_bits_;
    detail::mphf::RiceBitVector descriptors_;
    [[no_unique_address]] Hash hasher_{};
};

} // namespace algoat::hash

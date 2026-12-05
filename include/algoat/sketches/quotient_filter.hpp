/**
 * @file quotient_filter.hpp
 * @brief Cache-Local Quotient Filter (Bender et al., VLDB 2012) and Counting Quotient Filter
 *        (Pandey et al., ACM SIGMOD 2017) with BMI2 hardware-accelerated rank/select.
 */

#pragma once

#include "algoat/sketches/detail/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) &&           \
    !defined(ALGOAT_QUOTIENT_FILTER_SCALAR_ONLY)
#include <immintrin.h>
#endif

namespace algoat::sketches {

namespace detail {

template <std::size_t RemainderBits>
using RemainderStorageT = std::conditional_t<
    (RemainderBits <= 8), std::uint8_t,
    std::conditional_t<(RemainderBits <= 16), std::uint16_t,
                       std::conditional_t<(RemainderBits <= 32), std::uint32_t, std::uint64_t>>>;

[[nodiscard]] constexpr std::uint64_t low_bit_mask(std::size_t bits) noexcept {
    return (bits >= 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
}

/// @brief Computes inclusive 1-based rank of set bits in [0, pos] of a 64-bit word.
/// @param word 64-bit bitmask.
/// @param pos Zero-based bit index in [0, 63].
[[nodiscard]] constexpr std::uint32_t bitrank64(std::uint64_t word, std::uint32_t pos) noexcept {
    return static_cast<std::uint32_t>(std::popcount(word & ((2ULL << pos) - 1ULL)));
}

/// @brief Branchless, zero-LUT portable SWAR select64 (Vigna 2008 / broadword).
/// @return Zero-based bit index of the k-th set bit in [0, 63], or 64 if k >= popcount(word).
[[nodiscard]] constexpr std::uint32_t select64_broadword(std::uint64_t word,
                                                         std::uint32_t k) noexcept {
    if (k >= static_cast<std::uint32_t>(std::popcount(word))) {
        return 64U;
    }

    constexpr std::uint64_t kOnesStep4 = 0x1111111111111111ULL;
    constexpr std::uint64_t kOnesStep8 = 0x0101010101010101ULL;
    constexpr std::uint64_t kMSBsStep8 = 0x8080808080808080ULL;

    std::uint64_t s = word;
    s = s - ((s >> 1) & (0x5ULL * kOnesStep4));
    s = (s & (0x3ULL * kOnesStep4)) + ((s >> 2) & (0x3ULL * kOnesStep4));
    s = (s + (s >> 4)) & (0xFULL * kOnesStep8);
    const std::uint64_t byte_sums = s * kOnesStep8;

    const std::uint64_t k_step8 = static_cast<std::uint64_t>(k) * kOnesStep8;
    const std::uint64_t geq_k_step8 = ((k_step8 | kMSBsStep8) - byte_sums) & kMSBsStep8;
    const std::uint64_t place = static_cast<std::uint64_t>(std::popcount(geq_k_step8)) * 8ULL;
    const std::uint64_t byte_rank =
        static_cast<std::uint64_t>(k) - (((byte_sums << 8) >> place) & 0xFFULL);

    const std::uint64_t b = (word >> place) & 0xFFULL;
    const std::uint64_t spread = (b * kOnesStep8) & 0x8040201008040201ULL;
    const std::uint64_t bit_ones = ((spread + 0x7F7F7F7F7F7F7F7FULL) & kMSBsStep8) >> 7;
    const std::uint64_t bit_sums = bit_ones * kOnesStep8;
    const std::uint64_t geq_bit = (((byte_rank * kOnesStep8) | kMSBsStep8) - bit_sums) & kMSBsStep8;

    return static_cast<std::uint32_t>(place + static_cast<std::uint64_t>(std::popcount(geq_bit)));
}

/// @brief Hardware BMI2 (_pdep_u64 + _tzcnt_u64) select64 with portable SWAR fallback.
/// @return Zero-based bit index of the k-th set bit in [0, 63], or 64 if k >= popcount(word).
[[nodiscard]] inline std::uint32_t select64(std::uint64_t word, std::uint32_t k) noexcept {
    if (k >= 64U) {
        return 64U;
    }
#if ((defined(__BMI2__) && defined(__BMI__)) || (defined(_MSC_VER) && defined(__AVX2__))) &&       \
    (defined(__x86_64__) || defined(_M_X64)) && !defined(ALGOAT_QUOTIENT_FILTER_SCALAR_ONLY)
    return static_cast<std::uint32_t>(_tzcnt_u64(_pdep_u64(1ULL << k, word)));
#else
    return select64_broadword(word, k);
#endif
}

template <typename KeyType>
[[nodiscard]] inline std::uint64_t hash_to_fingerprint(const KeyType& key,
                                                       std::size_t p_bits) noexcept {
    const std::uint64_t h = hash_item(key);
    return (p_bits == 64U) ? h : (h >> (64U - p_bits));
}

template <typename RemainderT>
[[nodiscard]] constexpr std::pair<std::size_t, RemainderT>
split_fingerprint(std::uint64_t fp, std::size_t r_bits) noexcept {
    const std::size_t fq = static_cast<std::size_t>(fp >> r_bits);
    const auto fr = static_cast<RemainderT>(fp & low_bit_mask(r_bits));
    return {fq, fr};
}

} // namespace detail

/**
 * @brief Cache-Local Quotient Filter (Bender et al., VLDB 2012).
 *
 * Stores (q + r)-bit hash fingerprints in 64-byte aligned contiguous blocks of 64 slots
 * using Robin Hood linear probing with three 1-bit metadata flags (`is_occupied`,
 * `is_continuation`, `is_shifted`) and BMI2-accelerated run-boundary decoding.
 *
 * Supports exact deletions, linear-time resizing without hash recomputation, and
 * linear-time streaming merges. Guarantees zero false negatives and FPR <= 2^-r.
 *
 * @tparam KeyType Key domain type (supported by detail::hash_item).
 * @tparam RemainderBits Initial remainder bit-width in [1, 63].
 */
template <typename KeyType = std::uint64_t, std::size_t RemainderBits = 8>
    requires(RemainderBits >= 1 && RemainderBits <= 63)
class QuotientFilter {
public:
    using key_type = KeyType;

    explicit QuotientFilter(std::size_t quotient_bits) {
        init(quotient_bits, RemainderBits);
    }

    QuotientFilter(const QuotientFilter&) = default;
    QuotientFilter(QuotientFilter&&) noexcept = default;
    QuotientFilter& operator=(const QuotientFilter&) = default;
    QuotientFilter& operator=(QuotientFilter&&) noexcept = default;
    ~QuotientFilter() = default;

    /// @brief Inserts a key into the filter. Returns false if the filter is full.
    [[nodiscard]] bool insert(const KeyType& key) noexcept {
        const auto [fq, fr] = detail::split_fingerprint<RemainderType>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return insert_fp(fq, fr);
    }

    /// @brief Deletes one occurrence of key from the filter. Returns true if found and removed.
    bool remove(const KeyType& key) noexcept {
        const auto [fq, fr] = detail::split_fingerprint<RemainderType>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return remove_fp(fq, fr);
    }

    /// @brief Queries set membership: true if likely present, false if definitely absent.
    [[nodiscard]] bool contains(const KeyType& key) const noexcept {
        const auto [fq, fr] = detail::split_fingerprint<RemainderType>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return contains_fp(fq, fr);
    }

    /// @brief Returns the count of matching fingerprint occurrences in the filter.
    [[nodiscard]] std::uint64_t count(const KeyType& key) const noexcept {
        const auto [fq, fr] = detail::split_fingerprint<RemainderType>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return count_fp(fq, fr);
    }

    /// @brief Resizes the filter to 2^new_quotient_bits slots in O(N) time without rehashing.
    ///
    /// Preserves the total fingerprint width (q + r) by transferring bits between the quotient
    /// and remainder, guaranteeing zero false negatives and strong exception safety.
    void resize(std::size_t new_quotient_bits) {
        const std::size_t p_bits = q_bits_ + r_bits_;
        if (new_quotient_bits == 0U || new_quotient_bits >= p_bits) {
            throw std::invalid_argument(
                "QuotientFilter::resize requires 1 <= new_quotient_bits < q_bits + r_bits");
        }
        const std::size_t new_r_bits = p_bits - new_quotient_bits;
        if (new_r_bits > RemainderBits) {
            throw std::invalid_argument(
                "QuotientFilter::resize cannot exceed compile-time RemainderBits");
        }
        const std::size_t new_num_slots = std::size_t{1} << new_quotient_bits;
        if (occupied_slots_ > new_num_slots) {
            throw std::invalid_argument(
                "QuotientFilter::resize target capacity cannot fit existing elements");
        }
        if (new_quotient_bits == q_bits_) {
            return;
        }

        QuotientFilter target(new_quotient_bits, new_r_bits, PrivateTag{});
        AppendBuilder builder(target);
        SortedIterator it = make_iterator();
        while (!it.done) {
            const std::uint64_t fp = next_fingerprint(it);
            const auto [new_fq, new_fr] =
                detail::split_fingerprint<RemainderType>(fp, target.r_bits_);
            builder.append(new_fq, new_fr);
        }
        builder.finalize();
        *this = std::move(target);
    }

    /// @brief Merges another quotient filter of identical dimensions in O(N1 + N2) linear time.
    ///
    /// Streams both filters in ascending fingerprint order without recomputing hashes.
    /// Automatically expands quotient_bits if combined occupancy exceeds current capacity.
    void merge(const QuotientFilter& other) {
        if (q_bits_ != other.q_bits_ || r_bits_ != other.r_bits_) {
            throw std::invalid_argument(
                "QuotientFilter::merge requires identical quotient_bits and remainder_bits");
        }
        if (other.occupied_slots_ == 0U) {
            return;
        }

        const std::size_t total_items = occupied_slots_ + other.occupied_slots_;
        std::size_t target_q = q_bits_;
        std::size_t target_r = r_bits_;
        while ((std::size_t{1} << target_q) < total_items) {
            if (target_r <= 1U) {
                throw std::overflow_error(
                    "QuotientFilter::merge exceeds capacity with no remainder bits left to expand");
            }
            ++target_q;
            --target_r;
        }

        QuotientFilter target(target_q, target_r, PrivateTag{});
        AppendBuilder builder(target);
        SortedIterator it1 = make_iterator();
        SortedIterator it2 = other.make_iterator();

        bool has1 = !it1.done;
        std::uint64_t fp1 = has1 ? next_fingerprint(it1) : 0ULL;
        bool has2 = !it2.done;
        std::uint64_t fp2 = has2 ? other.next_fingerprint(it2) : 0ULL;

        while (has1 && has2) {
            if (fp1 <= fp2) {
                const auto [fq, fr] = detail::split_fingerprint<RemainderType>(fp1, target.r_bits_);
                builder.append(fq, fr);
                has1 = !it1.done;
                if (has1) {
                    fp1 = next_fingerprint(it1);
                }
            } else {
                const auto [fq, fr] = detail::split_fingerprint<RemainderType>(fp2, target.r_bits_);
                builder.append(fq, fr);
                has2 = !it2.done;
                if (has2) {
                    fp2 = other.next_fingerprint(it2);
                }
            }
        }
        while (has1) {
            const auto [fq, fr] = detail::split_fingerprint<RemainderType>(fp1, target.r_bits_);
            builder.append(fq, fr);
            has1 = !it1.done;
            if (has1) {
                fp1 = next_fingerprint(it1);
            }
        }
        while (has2) {
            const auto [fq, fr] = detail::split_fingerprint<RemainderType>(fp2, target.r_bits_);
            builder.append(fq, fr);
            has2 = !it2.done;
            if (has2) {
                fp2 = other.next_fingerprint(it2);
            }
        }
        builder.finalize();
        *this = std::move(target);
    }

    void clear() noexcept {
        for (auto& block : blocks_) {
            block = Block{};
        }
        occupied_slots_ = 0;
    }

    [[nodiscard]] double load_factor() const noexcept {
        return num_slots_ > 0
                   ? static_cast<double>(occupied_slots_) / static_cast<double>(num_slots_)
                   : 0.0;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return blocks_.size() * sizeof(Block);
    }

    [[nodiscard]] std::size_t quotient_bits() const noexcept {
        return q_bits_;
    }

    [[nodiscard]] std::size_t remainder_bits() const noexcept {
        return r_bits_;
    }

    [[nodiscard]] std::size_t capacity() const noexcept {
        return num_slots_;
    }

    [[nodiscard]] std::size_t occupied_slots() const noexcept {
        return occupied_slots_;
    }

private:
    struct PrivateTag {};
    using RemainderType = detail::RemainderStorageT<RemainderBits>;

    QuotientFilter(std::size_t quotient_bits, std::size_t remainder_bits, PrivateTag) {
        init(quotient_bits, remainder_bits);
    }

    std::size_t q_bits_{0};
    std::size_t r_bits_{RemainderBits};
    std::size_t num_slots_{0};
    std::size_t occupied_slots_{0};
    std::size_t slot_mask_{0};
    std::size_t block_mask_{0};
    std::uint64_t valid_mask_{~0ULL};

    // 64-byte aligned contiguous blocks
    struct alignas(64) Block {
        std::uint64_t is_occupied{0};
        std::uint64_t is_continuation{0};
        std::uint64_t is_shifted{0};
        std::array<RemainderType, 64> remainders{};
    };
    std::vector<Block> blocks_;

    void init(std::size_t quotient_bits, std::size_t remainder_bits) {
        if (quotient_bits == 0U || remainder_bits == 0U || remainder_bits > RemainderBits ||
            quotient_bits > 64U - remainder_bits) {
            throw std::invalid_argument(
                "QuotientFilter requires 1 <= quotient_bits, 1 <= remainder_bits <= RemainderBits, "
                "and quotient_bits + remainder_bits <= 64");
        }
        q_bits_ = quotient_bits;
        r_bits_ = remainder_bits;
        num_slots_ = std::size_t{1} << q_bits_;
        occupied_slots_ = 0;
        slot_mask_ = num_slots_ - 1U;
        const std::size_t num_blocks = std::max<std::size_t>(1U, num_slots_ >> 6);
        block_mask_ = num_blocks - 1U;
        valid_mask_ = (q_bits_ < 6U) ? ((1ULL << num_slots_) - 1ULL) : ~0ULL;
        blocks_.assign(num_blocks, Block{});
    }

    [[nodiscard]] std::size_t incr(std::size_t idx) const noexcept {
        return (idx + 1U) & slot_mask_;
    }

    [[nodiscard]] bool is_occupied(std::size_t idx) const noexcept {
        return ((blocks_[idx >> 6].is_occupied >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool is_continuation(std::size_t idx) const noexcept {
        return ((blocks_[idx >> 6].is_continuation >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool is_shifted(std::size_t idx) const noexcept {
        return ((blocks_[idx >> 6].is_shifted >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool is_empty(std::size_t idx) const noexcept {
        const Block& blk = blocks_[idx >> 6];
        const std::uint64_t bit = 1ULL << (idx & 63U);
        return ((blk.is_occupied | blk.is_continuation | blk.is_shifted) & bit) == 0ULL;
    }

    void set_occupied(std::size_t idx, bool val) noexcept {
        const std::uint64_t bit = 1ULL << (idx & 63U);
        if (val) {
            blocks_[idx >> 6].is_occupied |= bit;
        } else {
            blocks_[idx >> 6].is_occupied &= ~bit;
        }
    }

    void set_continuation(std::size_t idx, bool val) noexcept {
        const std::uint64_t bit = 1ULL << (idx & 63U);
        if (val) {
            blocks_[idx >> 6].is_continuation |= bit;
        } else {
            blocks_[idx >> 6].is_continuation &= ~bit;
        }
    }

    void set_shifted(std::size_t idx, bool val) noexcept {
        const std::uint64_t bit = 1ULL << (idx & 63U);
        if (val) {
            blocks_[idx >> 6].is_shifted |= bit;
        } else {
            blocks_[idx >> 6].is_shifted &= ~bit;
        }
    }

    [[nodiscard]] RemainderType get_remainder(std::size_t idx) const noexcept {
        return blocks_[idx >> 6].remainders[idx & 63U];
    }

    void set_remainder(std::size_t idx, RemainderType rem) noexcept {
        blocks_[idx >> 6].remainders[idx & 63U] = rem;
    }

    [[nodiscard]] std::size_t find_cluster_start(std::size_t fq) const noexcept {
        std::size_t blk = fq >> 6;
        const auto bit = static_cast<std::uint32_t>(fq & 63U);
        std::uint64_t candidates =
            (~blocks_[blk].is_shifted) & valid_mask_ & ((2ULL << bit) - 1ULL);
        if (candidates != 0ULL) {
            return (blk << 6) | static_cast<std::size_t>(63U - std::countl_zero(candidates));
        }
        if (q_bits_ < 6U) {
            candidates = (~blocks_[0].is_shifted) & valid_mask_;
            return static_cast<std::size_t>(63U - std::countl_zero(candidates));
        }
        do {
            blk = (blk - 1U) & block_mask_;
            candidates = ~blocks_[blk].is_shifted;
        } while (candidates == 0ULL);
        return (blk << 6) | static_cast<std::size_t>(63U - std::countl_zero(candidates));
    }

    [[nodiscard]] std::size_t count_occupied_cyclic(std::size_t from,
                                                    std::size_t to) const noexcept {
        if (q_bits_ < 6U) {
            const std::uint64_t occ = blocks_[0].is_occupied & valid_mask_;
            if (from < to) {
                const std::uint64_t mask = ((1ULL << to) - 1ULL) & (~0ULL << from);
                return static_cast<std::size_t>(std::popcount(occ & mask));
            }
            const std::uint64_t hi = occ & (~0ULL << from);
            const std::uint64_t lo = (to == 0U) ? 0ULL : (occ & ((1ULL << to) - 1ULL));
            return static_cast<std::size_t>(std::popcount(hi) + std::popcount(lo));
        }

        std::size_t blk = from >> 6;
        const std::size_t end_blk = to >> 6;
        const auto from_bit = static_cast<std::uint32_t>(from & 63U);
        const auto to_bit = static_cast<std::uint32_t>(to & 63U);

        if (blk == end_blk && from < to) {
            const std::uint64_t mask = ((1ULL << to_bit) - 1ULL) & (~0ULL << from_bit);
            return static_cast<std::size_t>(std::popcount(blocks_[blk].is_occupied & mask));
        }

        std::size_t total =
            static_cast<std::size_t>(std::popcount(blocks_[blk].is_occupied & (~0ULL << from_bit)));
        blk = (blk + 1U) & block_mask_;
        while (blk != end_blk) {
            total += static_cast<std::size_t>(std::popcount(blocks_[blk].is_occupied));
            blk = (blk + 1U) & block_mask_;
        }
        if (to_bit > 0U) {
            total += static_cast<std::size_t>(
                std::popcount(blocks_[end_blk].is_occupied & ((1ULL << to_bit) - 1ULL)));
        }
        return total;
    }

    [[nodiscard]] std::size_t find_run_index(std::size_t fq) const noexcept {
        const std::size_t b = find_cluster_start(fq);
        if (b == fq) {
            return b;
        }

        std::size_t remaining = count_occupied_cyclic(b, fq) - 1U;
        const std::size_t start_slot = incr(b);
        std::size_t blk = start_slot >> 6;
        const auto start_bit = static_cast<std::uint32_t>(start_slot & 63U);
        std::uint64_t w = (~blocks_[blk].is_continuation) & valid_mask_ & (~0ULL << start_bit);

        while (true) {
            const auto pop = static_cast<std::size_t>(std::popcount(w));
            if (remaining < pop) {
                return (blk << 6) | static_cast<std::size_t>(
                                        detail::select64(w, static_cast<std::uint32_t>(remaining)));
            }
            remaining -= pop;
            blk = (blk + 1U) & block_mask_;
            w = (~blocks_[blk].is_continuation) & valid_mask_;
        }
    }

    bool insert_fp(std::size_t fq, RemainderType fr) noexcept {
        if (occupied_slots_ >= num_slots_) {
            return false;
        }

        if (is_empty(fq)) {
            set_remainder(fq, fr);
            set_occupied(fq, true);
            set_continuation(fq, false);
            set_shifted(fq, false);
            ++occupied_slots_;
            return true;
        }

        const bool was_occupied = is_occupied(fq);
        if (!was_occupied) {
            set_occupied(fq, true);
        }

        const std::size_t run_start = find_run_index(fq);
        std::size_t s = run_start;
        bool new_cont = false;
        bool new_shift = true;

        if (was_occupied) {
            do {
                const RemainderType rem = get_remainder(s);
                if (rem >= fr) {
                    break;
                }
                s = incr(s);
            } while (is_continuation(s));

            if (s == run_start) {
                set_continuation(s, true);
                new_cont = false;
                new_shift = (s != fq);
            } else {
                new_cont = true;
                new_shift = true;
            }
        }

        // Right-shift elements until an empty slot is reached; is_occupied remains pinned.
        RemainderType curr_rem = fr;
        bool curr_cont = new_cont;
        bool curr_shift = new_shift;

        while (true) {
            const bool slot_was_empty = is_empty(s);
            const RemainderType prev_rem = get_remainder(s);
            const bool prev_cont = is_continuation(s);

            set_remainder(s, curr_rem);
            set_continuation(s, curr_cont);
            set_shifted(s, curr_shift);

            if (slot_was_empty) {
                break;
            }

            curr_rem = prev_rem;
            curr_cont = prev_cont;
            curr_shift = true;
            s = incr(s);
        }

        ++occupied_slots_;
        return true;
    }

    bool remove_fp(std::size_t fq, RemainderType fr) noexcept {
        if (!is_occupied(fq)) {
            return false;
        }

        const std::size_t run_start = find_run_index(fq);
        std::size_t s = run_start;
        bool found = false;
        do {
            const RemainderType rem = get_remainder(s);
            if (rem == fr) {
                found = true;
                break;
            }
            if (rem > fr) {
                return false;
            }
            s = incr(s);
        } while (is_continuation(s));

        if (!found) {
            return false;
        }

        const std::size_t next = incr(s);
        const bool is_head = (s == run_start);
        const bool has_next_in_run = is_continuation(next);

        if (is_head && !has_next_in_run) {
            set_occupied(fq, false);
        }

        // Single-pass left shift handling multi-cluster splits without premature is_continuation
        // clear.
        std::size_t prev = s;
        std::size_t curr = next;
        std::size_t sp = fq;
        bool promote_next_to_head = (is_head && has_next_in_run);

        while (is_shifted(curr)) {
            const RemainderType curr_rem = get_remainder(curr);
            bool curr_cont = is_continuation(curr);

            if (promote_next_to_head) {
                curr_cont = false;
                promote_next_to_head = false;
            } else if (!curr_cont) {
                do {
                    sp = incr(sp);
                } while (!is_occupied(sp));
            }

            set_remainder(prev, curr_rem);
            set_continuation(prev, curr_cont);
            set_shifted(prev, prev != sp);

            prev = curr;
            curr = incr(curr);
        }

        set_remainder(prev, RemainderType{0});
        set_continuation(prev, false);
        set_shifted(prev, false);

        --occupied_slots_;
        return true;
    }

    [[nodiscard]] bool contains_fp(std::size_t fq, RemainderType fr) const noexcept {
        if (!is_occupied(fq)) {
            return false;
        }
        std::size_t s = find_run_index(fq);
        do {
            const RemainderType rem = get_remainder(s);
            if (rem == fr) {
                return true;
            }
            if (rem > fr) {
                return false;
            }
            s = incr(s);
        } while (is_continuation(s));
        return false;
    }

    [[nodiscard]] std::uint64_t count_fp(std::size_t fq, RemainderType fr) const noexcept {
        if (!is_occupied(fq)) {
            return 0ULL;
        }
        std::size_t s = find_run_index(fq);
        std::uint64_t matches = 0ULL;
        do {
            const RemainderType rem = get_remainder(s);
            if (rem == fr) {
                ++matches;
            } else if (rem > fr) {
                break;
            }
            s = incr(s);
        } while (is_continuation(s));
        return matches;
    }

    struct SortedIterator {
        std::size_t q{0};
        std::size_t s{0};
        bool done{true};
    };

    [[nodiscard]] std::size_t find_next_occupied(std::size_t q_from) const noexcept {
        if (q_from >= num_slots_) {
            return num_slots_;
        }
        std::size_t blk = q_from >> 6;
        const auto bit = static_cast<std::uint32_t>(q_from & 63U);
        std::uint64_t w = blocks_[blk].is_occupied & valid_mask_ & (~0ULL << bit);
        if (w != 0ULL) {
            return (blk << 6) | static_cast<std::size_t>(std::countr_zero(w));
        }
        const std::size_t num_blocks = blocks_.size();
        for (++blk; blk < num_blocks; ++blk) {
            w = blocks_[blk].is_occupied & valid_mask_;
            if (w != 0ULL) {
                return (blk << 6) | static_cast<std::size_t>(std::countr_zero(w));
            }
        }
        return num_slots_;
    }

    [[nodiscard]] SortedIterator make_iterator() const noexcept {
        const std::size_t q = find_next_occupied(0U);
        if (q >= num_slots_) {
            return SortedIterator{num_slots_, 0U, true};
        }
        return SortedIterator{q, find_run_index(q), false};
    }

    [[nodiscard]] std::uint64_t next_fingerprint(SortedIterator& it) const noexcept {
        const std::uint64_t fp = (static_cast<std::uint64_t>(it.q) << r_bits_) |
                                 static_cast<std::uint64_t>(get_remainder(it.s));
        it.s = incr(it.s);
        if (is_continuation(it.s)) {
            return fp;
        }
        it.q = find_next_occupied(it.q + 1U);
        if (it.q >= num_slots_) {
            it.done = true;
        } else if (!is_shifted(it.s)) {
            it.s = it.q;
        }
        return fp;
    }

    // Linear O(N) worst-case sorted append builder with single-pass wrapped-tail compaction.
    struct AppendBuilder {
        explicit AppendBuilder(QuotientFilter& target) noexcept : target_(target) {}

        QuotientFilter& target_;
        bool has_prev{false};
        bool has_wrapped{false};
        bool colliding{false};
        std::size_t prev_fq{0};
        std::size_t tail{0};
        std::size_t collision_slot{0};
        std::vector<std::pair<std::size_t, RemainderType>> overflow_tail;

        void append(std::size_t fq, RemainderType fr) {
            if (colliding) {
                overflow_tail.emplace_back(fq, fr);
                return;
            }
            if (!has_prev || (!has_wrapped && fq > tail)) {
                target_.set_remainder(fq, fr);
                target_.set_occupied(fq, true);
                target_.set_continuation(fq, false);
                target_.set_shifted(fq, false);
                ++target_.occupied_slots_;
                tail = fq;
                prev_fq = fq;
                has_prev = true;
                return;
            }

            const std::size_t next_slot = target_.incr(tail);
            if (next_slot == 0U) {
                has_wrapped = true;
            }
            if (has_wrapped && !target_.is_empty(next_slot)) {
                colliding = true;
                collision_slot = next_slot;
                overflow_tail.emplace_back(fq, fr);
                return;
            }

            target_.set_occupied(fq, true);
            target_.set_remainder(next_slot, fr);
            target_.set_continuation(next_slot, fq == prev_fq);
            target_.set_shifted(next_slot, true);
            ++target_.occupied_slots_;
            tail = next_slot;
            prev_fq = fq;
        }

        // Shifts displaced low-index entries right in a single linear O(N) pass if the wrapped
        // tail collided with earlier clusters.
        void finalize() {
            if (overflow_tail.empty()) {
                return;
            }
            const std::size_t k = overflow_tail.size();
            std::vector<std::size_t> empties(k);
            std::size_t scan = collision_slot;
            for (std::size_t i = 0U; i < k; ++i) {
                while (!target_.is_empty(scan)) {
                    ++scan;
                }
                empties[i] = scan;
                ++scan;
            }

            // Shift segments right-to-left across the k empty slots, keeping is_occupied pinned.
            for (std::size_t seg = k; seg > 0U; --seg) {
                const std::size_t seg_start =
                    (seg == 1U) ? collision_slot : (empties[seg - 2U] + 1U);
                const std::size_t seg_end = empties[seg - 1U];
                const std::size_t dist = k - (seg - 1U);
                for (std::size_t idx = seg_end; idx > seg_start; --idx) {
                    const std::size_t src = idx - 1U;
                    const std::size_t dst = src + dist;
                    target_.set_remainder(dst, target_.get_remainder(src));
                    target_.set_continuation(dst, target_.is_continuation(src));
                    target_.set_shifted(dst, true);
                }
            }

            // Place the sorted wrapped tail entries into [collision_slot, collision_slot + k).
            for (std::size_t i = 0U; i < k; ++i) {
                const auto [fq, fr] = overflow_tail[i];
                const std::size_t dst = collision_slot + i;
                target_.set_occupied(fq, true);
                target_.set_remainder(dst, fr);
                target_.set_continuation(dst, fq == prev_fq);
                target_.set_shifted(dst, true);
                prev_fq = fq;
            }
            target_.occupied_slots_ += k;
        }
    };
};

/**
 * @brief Cache-Local Counting Quotient Filter (Pandey et al., ACM SIGMOD 2017).
 *
 * Implements the Rank-and-Select Quotient Filter (RSQF) with variable-length inline
 * counter encoding inside 64-byte aligned blocks (`occupieds`, `runends`, `offset`,
 * and 64 packed remainders). Supports exact frequency tracking on Zipfian streams
 * using O(log_{2^r}(c)) slots per distinct item, BMI2-accelerated rank/select run
 * boundary resolution, frequency decrements, linear-time resizing, and streaming merges.
 *
 * @tparam KeyType Key domain type (supported by detail::hash_item).
 * @tparam RemainderBits Initial remainder bit-width in [2, 63] (r >= 2 required for counters).
 */
template <typename KeyType = std::uint64_t, std::size_t RemainderBits = 8>
    requires(RemainderBits >= 2 && RemainderBits <= 63)
class CountingQuotientFilter {
public:
    using key_type = KeyType;

    explicit CountingQuotientFilter(std::size_t quotient_bits) {
        init(quotient_bits, RemainderBits);
    }

    CountingQuotientFilter(const CountingQuotientFilter&) = default;
    CountingQuotientFilter(CountingQuotientFilter&&) noexcept = default;
    CountingQuotientFilter& operator=(const CountingQuotientFilter&) = default;
    CountingQuotientFilter& operator=(CountingQuotientFilter&&) noexcept = default;
    ~CountingQuotientFilter() = default;

    /// @brief Inserts `count` occurrences of key (default 1). Returns false if insufficient space.
    [[nodiscard]] bool insert(const KeyType& key, std::uint64_t count = 1ULL) noexcept {
        if (count == 0ULL) {
            return true;
        }
        const auto [fq, fr] = detail::split_fingerprint<std::uint64_t>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return insert_fp(fq, fr, count);
    }

    /// @brief Decrements frequency of key by `count` (default 1); removes key if count reaches 0.
    /// @return true if the key was present and decremented/removed, false if absent or count == 0.
    bool remove(const KeyType& key, std::uint64_t count = 1ULL) noexcept {
        if (count == 0ULL) {
            return false;
        }
        const auto [fq, fr] = detail::split_fingerprint<std::uint64_t>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return remove_fp(fq, fr, count);
    }

    /// @brief Queries membership: true if key is likely present, false if definitely absent.
    [[nodiscard]] bool contains(const KeyType& key) const noexcept {
        return count(key) > 0ULL;
    }

    /// @brief Returns the exact stored frequency count for key (0 if definitely absent).
    [[nodiscard]] std::uint64_t count(const KeyType& key) const noexcept {
        const auto [fq, fr] = detail::split_fingerprint<std::uint64_t>(
            detail::hash_to_fingerprint(key, q_bits_ + r_bits_), r_bits_);
        return count_fp(fq, fr);
    }

    /// @brief Resizes the CQF to 2^new_quotient_bits slots in O(N) time without rehashing.
    void resize(std::size_t new_quotient_bits) {
        const std::size_t p_bits = q_bits_ + r_bits_;
        if (new_quotient_bits == 0U || new_quotient_bits > p_bits - 2U) {
            throw std::invalid_argument(
                "CountingQuotientFilter::resize requires 1 <= new_quotient_bits <= q_bits + "
                "r_bits - 2");
        }
        const std::size_t new_r_bits = p_bits - new_quotient_bits;
        if (new_r_bits > RemainderBits) {
            throw std::invalid_argument(
                "CountingQuotientFilter::resize cannot exceed compile-time RemainderBits");
        }
        if (new_quotient_bits == q_bits_) {
            return;
        }

        CountingQuotientFilter target(new_quotient_bits, new_r_bits, PrivateTag{});
        SortedAppendBuilder builder(target);
        SortedIterator it = make_iterator();
        while (!it.done) {
            const auto [fp, cnt] = next_entry(it);
            const auto [new_fq, new_fr] =
                detail::split_fingerprint<std::uint64_t>(fp, target.r_bits_);
            if (!builder.append(new_fq, new_fr, cnt)) {
                throw std::overflow_error(
                    "CountingQuotientFilter::resize target capacity cannot fit re-encoded entries");
            }
        }
        *this = std::move(target);
    }

    /// @brief Merges another CQF of identical dimensions in O(N1 + N2) linear time, summing counts.
    void merge(const CountingQuotientFilter& other) {
        if (q_bits_ != other.q_bits_ || r_bits_ != other.r_bits_) {
            throw std::invalid_argument(
                "CountingQuotientFilter::merge requires identical quotient_bits and "
                "remainder_bits");
        }
        if (other.occupied_slots_ == 0U) {
            return;
        }

        std::size_t target_q = q_bits_;
        std::size_t target_r = r_bits_;
        while (true) {
            CountingQuotientFilter target(target_q, target_r, PrivateTag{});
            if (try_stream_merge(other, target)) {
                *this = std::move(target);
                return;
            }
            if (target_r <= 2U) {
                throw std::overflow_error(
                    "CountingQuotientFilter::merge exceeds capacity with no remainder bits left "
                    "to expand");
            }
            ++target_q;
            --target_r;
        }
    }

    void clear() noexcept {
        for (auto& block : blocks_) {
            block = Block{};
        }
        occupied_slots_ = 0;
        distinct_elements_ = 0;
        total_count_lo_ = 0;
        total_count_hi_ = 0;
    }

    [[nodiscard]] double load_factor() const noexcept {
        return num_slots_ > 0
                   ? static_cast<double>(occupied_slots_) / static_cast<double>(num_slots_)
                   : 0.0;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return blocks_.size() * sizeof(Block);
    }

    [[nodiscard]] std::size_t quotient_bits() const noexcept {
        return q_bits_;
    }

    [[nodiscard]] std::size_t remainder_bits() const noexcept {
        return r_bits_;
    }

    [[nodiscard]] std::size_t capacity() const noexcept {
        return num_slots_;
    }

    [[nodiscard]] std::size_t occupied_slots() const noexcept {
        return occupied_slots_;
    }

    [[nodiscard]] std::uint64_t distinct_elements() const noexcept {
        return distinct_elements_;
    }

    [[nodiscard]] std::uint64_t total_count() const noexcept {
        return (total_count_hi_ > 0ULL) ? std::numeric_limits<std::uint64_t>::max()
                                        : total_count_lo_;
    }

private:
    struct PrivateTag {};
    enum class RunEndOp : std::uint8_t { NewRun, AtRunEnd, MidRun };
    using RemainderType = detail::RemainderStorageT<RemainderBits>;
    static constexpr std::size_t kMaxCounterSlots = 68U;

    std::size_t q_bits_{0};
    std::size_t r_bits_{RemainderBits};
    std::size_t num_slots_{0};
    std::size_t xnslots_{0};
    std::size_t occupied_slots_{0};
    std::uint64_t distinct_elements_{0};
    std::uint64_t total_count_lo_{0};
    std::uint64_t total_count_hi_{0};

    // 64-byte aligned RSQF / CQF block (64 slots per block)
    struct alignas(64) Block {
        std::uint64_t occupieds{0};
        std::uint64_t runends{0};
        std::uint32_t offset{0};
        std::array<RemainderType, 64> remainders{};
    };
    std::vector<Block> blocks_;

    CountingQuotientFilter(std::size_t quotient_bits, std::size_t remainder_bits, PrivateTag) {
        init(quotient_bits, remainder_bits);
    }

    static constexpr std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
        constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
        return (a > kMax - b) ? kMax : (a + b);
    }

    void add_total_count(std::uint64_t delta) noexcept {
        const std::uint64_t prev = total_count_lo_;
        total_count_lo_ += delta;
        if (total_count_lo_ < prev) {
            ++total_count_hi_;
        }
    }

    void sub_total_count(std::uint64_t delta) noexcept {
        const std::uint64_t prev = total_count_lo_;
        total_count_lo_ -= delta;
        if (prev < delta) {
            --total_count_hi_;
        }
    }

    void init(std::size_t quotient_bits, std::size_t remainder_bits) {
        if (quotient_bits == 0U || remainder_bits < 2U || remainder_bits > RemainderBits ||
            quotient_bits > 64U - remainder_bits) {
            throw std::invalid_argument(
                "CountingQuotientFilter requires 1 <= quotient_bits, "
                "2 <= remainder_bits <= RemainderBits, and quotient_bits + remainder_bits <= 64");
        }
        q_bits_ = quotient_bits;
        r_bits_ = remainder_bits;
        num_slots_ = std::size_t{1} << q_bits_;
        const std::size_t extra = std::max<std::size_t>(
            128U, static_cast<std::size_t>(10.0 * std::sqrt(static_cast<double>(num_slots_))));
        const std::size_t num_blocks = (num_slots_ + extra + 63U) >> 6;
        xnslots_ = num_blocks << 6;
        occupied_slots_ = 0;
        distinct_elements_ = 0;
        total_count_lo_ = 0;
        total_count_hi_ = 0;
        blocks_.assign(num_blocks, Block{});
    }

    [[nodiscard]] bool is_occupied(std::size_t idx) const noexcept {
        return ((blocks_[idx >> 6].occupieds >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] bool is_runend(std::size_t idx) const noexcept {
        return ((blocks_[idx >> 6].runends >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    void set_occupied(std::size_t idx, bool val) noexcept {
        const std::uint64_t bit = 1ULL << (idx & 63U);
        if (val) {
            blocks_[idx >> 6].occupieds |= bit;
        } else {
            blocks_[idx >> 6].occupieds &= ~bit;
        }
    }

    void set_runend(std::size_t idx, bool val) noexcept {
        const std::uint64_t bit = 1ULL << (idx & 63U);
        if (val) {
            blocks_[idx >> 6].runends |= bit;
        } else {
            blocks_[idx >> 6].runends &= ~bit;
        }
    }

    [[nodiscard]] std::uint64_t get_slot(std::size_t idx) const noexcept {
        return static_cast<std::uint64_t>(blocks_[idx >> 6].remainders[idx & 63U]);
    }

    void set_slot(std::size_t idx, std::uint64_t val) noexcept {
        blocks_[idx >> 6].remainders[idx & 63U] =
            static_cast<RemainderType>(val & detail::low_bit_mask(r_bits_));
    }

    [[nodiscard]] static std::uint32_t bitselect_from(std::uint64_t word, std::uint32_t ignore_bits,
                                                      std::uint32_t rank) noexcept {
        const std::uint64_t masked = (ignore_bits == 0U) ? word : (word & (~0ULL << ignore_bits));
        return detail::select64(masked, rank);
    }

    [[nodiscard]] static std::uint32_t popcnt_from(std::uint64_t word,
                                                   std::uint32_t ignore_bits) noexcept {
        const std::uint64_t masked = (ignore_bits == 0U) ? word : (word & (~0ULL << ignore_bits));
        return static_cast<std::uint32_t>(std::popcount(masked));
    }

    [[nodiscard]] std::size_t run_end(std::size_t bucket_index) const noexcept {
        const std::size_t bucket_blk = bucket_index >> 6;
        const auto intrablock_off = static_cast<std::uint32_t>(bucket_index & 63U);
        const std::size_t blk_offset = blocks_[bucket_blk].offset;

        const std::uint32_t intrablock_rank =
            detail::bitrank64(blocks_[bucket_blk].occupieds, intrablock_off);

        if (intrablock_rank == 0U) {
            if (blk_offset <= intrablock_off) {
                return bucket_index;
            }
            return (bucket_blk << 6) + blk_offset - 1U;
        }

        std::size_t re_blk = bucket_blk + (blk_offset >> 6);
        auto ignore_bits = static_cast<std::uint32_t>(blk_offset & 63U);
        std::uint32_t re_rank = intrablock_rank - 1U;
        std::uint32_t re_off = bitselect_from(blocks_[re_blk].runends, ignore_bits, re_rank);

        while (re_off == 64U) {
            re_rank -= popcnt_from(blocks_[re_blk].runends, ignore_bits);
            ++re_blk;
            ignore_bits = 0U;
            re_off = bitselect_from(blocks_[re_blk].runends, 0U, re_rank);
        }

        const std::size_t re_index = (re_blk << 6) + re_off;
        return std::max(re_index, bucket_index);
    }

    [[nodiscard]] std::size_t run_start(std::size_t fq) const noexcept {
        return (fq == 0U) ? 0U : std::max(fq, run_end(fq - 1U) + 1U);
    }

    [[nodiscard]] std::int64_t offset_lower_bound(std::size_t slot_index) const noexcept {
        const Block& b = blocks_[slot_index >> 6];
        const auto j = static_cast<std::uint32_t>(slot_index & 63U);
        const std::size_t boff = b.offset;
        const std::uint32_t occ = detail::bitrank64(b.occupieds, j);
        if (boff <= j) {
            std::uint32_t re = 0U;
            if (j > 0U) {
                const std::uint64_t mask = ((1ULL << j) - 1ULL) & (~0ULL << boff);
                re = static_cast<std::uint32_t>(std::popcount(b.runends & mask));
            }
            return static_cast<std::int64_t>(occ) - static_cast<std::int64_t>(re);
        }
        return static_cast<std::int64_t>(boff - j) + static_cast<std::int64_t>(occ);
    }

    [[nodiscard]] bool is_empty(std::size_t slot_index) const noexcept {
        return offset_lower_bound(slot_index) == 0;
    }

    [[nodiscard]] std::size_t find_first_empty_slot(std::size_t from) const noexcept {
        while (from < xnslots_) {
            const std::int64_t step = offset_lower_bound(from);
            if (step == 0) {
                return from;
            }
            from += static_cast<std::size_t>(step);
        }
        return xnslots_;
    }

    static constexpr std::uint64_t shift_into_b(std::uint64_t a, std::uint64_t b,
                                                std::uint32_t bstart, std::uint32_t bend,
                                                std::uint32_t amount) noexcept {
        const std::uint32_t width = bend - bstart;
        const std::uint64_t b_shifted_mask = ((width == 64U) ? ~0ULL : ((1ULL << width) - 1ULL))
                                             << bstart;
        const std::uint64_t a_comp =
            (bstart == 0U) ? ((a >> (64U - amount)) & b_shifted_mask) : 0ULL;
        const std::uint64_t b_shifted = ((b_shifted_mask & b) << amount) & b_shifted_mask;
        return a_comp | b_shifted | (b & ~b_shifted_mask);
    }

    void shift_remainders(std::size_t first, std::size_t last, std::size_t distance) noexcept {
        if (distance == 1U) {
            const std::size_t start_blk = first >> 6;
            const std::size_t start_off = first & 63U;
            std::size_t empty_blk = (last + 1U) >> 6;
            std::size_t empty_off = (last + 1U) & 63U;

            while (start_blk < empty_blk) {
                if (empty_off > 0U) {
                    std::memmove(&blocks_[empty_blk].remainders[1],
                                 &blocks_[empty_blk].remainders[0],
                                 empty_off * sizeof(RemainderType));
                }
                blocks_[empty_blk].remainders[0] = blocks_[empty_blk - 1U].remainders[63];
                --empty_blk;
                empty_off = 63U;
            }

            if (empty_off > start_off) {
                std::memmove(&blocks_[empty_blk].remainders[start_off + 1U],
                             &blocks_[empty_blk].remainders[start_off],
                             (empty_off - start_off) * sizeof(RemainderType));
            }
            return;
        }

        for (std::size_t idx = last + 1U; idx > first; --idx) {
            set_slot(idx - 1U + distance, get_slot(idx - 1U));
        }
    }

    void shift_runends(std::size_t first, std::size_t last, std::size_t distance) noexcept {
        if (distance >= 64U) {
            for (std::size_t idx = last + 1U; idx > first; --idx) {
                set_runend(idx - 1U + distance, is_runend(idx - 1U));
            }
            for (std::size_t idx = first; idx < first + distance; ++idx) {
                set_runend(idx, false);
            }
            return;
        }

        const auto dist = static_cast<std::uint32_t>(distance);
        const std::size_t first_word = first >> 6;
        const auto bstart = static_cast<std::uint32_t>(first & 63U);
        const std::size_t end_exclusive = last + distance + 1U;
        std::size_t last_word = (end_exclusive - 1U) >> 6;
        auto bend = static_cast<std::uint32_t>(((end_exclusive - 1U) & 63U) + 1U);

        while (last_word != first_word) {
            blocks_[last_word].runends = shift_into_b(blocks_[last_word - 1U].runends,
                                                      blocks_[last_word].runends, 0U, bend, dist);
            bend = 64U;
            --last_word;
        }
        blocks_[last_word].runends =
            shift_into_b(0ULL, blocks_[last_word].runends, bstart, bend, dist);
    }

    // Encodes (remainder, counter) into the tail of `buf` and returns pointer to first slot.
    // Encoding (Pandey et al., SIGMOD 2017):
    //   0 xs:    (empty)
    //   1 x:     x
    //   2 xs:    x x
    //   3 0s:    0 0 0
    //   3 x>0:   x 0 x
    //   >2 x>0:  x [0 if msd >= x] c_k ... c_1 x   (base 2^r - 2, encoding counter - 3)
    //   >3 0s:   0 c_k ... c_1 0 0                 (base 2^r - 1, encoding counter - 4)
    [[nodiscard]] std::uint64_t* encode_counter(std::uint64_t remainder, std::uint64_t counter,
                                                std::uint64_t* end_ptr) const noexcept {
        std::uint64_t* p = end_ptr;
        if (counter == 0ULL) {
            return p;
        }

        *--p = remainder;
        if (counter == 1ULL) {
            return p;
        }
        if (counter == 2ULL) {
            *--p = remainder;
            return p;
        }
        if (counter == 3ULL) {
            *--p = 0ULL;
            *--p = remainder;
            return p;
        }

        std::uint64_t base = (1ULL << r_bits_) - 1ULL;
        if (remainder == 0ULL) {
            *--p = 0ULL;
            counter -= 4ULL;
        } else {
            --base;
            counter -= 3ULL;
        }

        std::uint64_t digit = 0ULL;
        do {
            digit = counter % base;
            ++digit; // zero is reserved
            if (remainder != 0ULL && digit >= remainder) {
                ++digit;
            }
            *--p = digit;
            counter /= base;
        } while (counter != 0ULL);

        if (remainder != 0ULL && digit >= remainder) {
            *--p = 0ULL;
        }
        *--p = remainder;
        return p;
    }

    // Decodes counter starting at `index`; returns inclusive end slot of this counter.
    [[nodiscard]] std::size_t decode_counter(std::size_t index, std::uint64_t& remainder,
                                             std::uint64_t& out_count) const noexcept {
        const std::uint64_t rem = get_slot(index);
        remainder = rem;

        if (is_runend(index)) {
            out_count = 1ULL;
            return index;
        }

        std::uint64_t digit = get_slot(index + 1U);
        if (is_runend(index + 1U)) {
            out_count = (digit == rem) ? 2ULL : 1ULL;
            return index + ((digit == rem) ? 1U : 0U);
        }

        if (rem > 0ULL && digit >= rem) {
            out_count = (digit == rem) ? 2ULL : 1ULL;
            return index + ((digit == rem) ? 1U : 0U);
        }

        if (rem > 0ULL && digit == 0ULL && get_slot(index + 2U) == rem) {
            out_count = 3ULL;
            return index + 2U;
        }

        if (rem == 0ULL && digit == 0ULL) {
            if (get_slot(index + 2U) == 0ULL) {
                out_count = 3ULL;
                return index + 2U;
            }
            out_count = 2ULL;
            return index + 1U;
        }

        std::uint64_t cnt = 0ULL;
        const std::uint64_t base = (1ULL << r_bits_) - ((rem != 0ULL) ? 2ULL : 1ULL);
        std::size_t end = index + 1U;
        while (digit != rem && !is_runend(end)) {
            if (digit > rem) {
                --digit;
            }
            if (digit != 0ULL && rem != 0ULL) {
                --digit;
            }
            cnt = cnt * base + digit;
            ++end;
            digit = get_slot(end);
        }

        if (rem != 0ULL) {
            out_count = cnt + 3ULL;
            return end;
        }

        if (is_runend(end) || get_slot(end + 1U) != 0ULL) {
            out_count = 1ULL;
            return index;
        }

        out_count = cnt + 4ULL;
        return end + 1U;
    }

    bool insert_replace_slots_and_shift(RunEndOp op, std::size_t bucket_index,
                                        std::size_t overwrite_index, const std::uint64_t* encoded,
                                        std::size_t total_len, std::size_t noverwrites) noexcept {
        const std::size_t ninserts = total_len - noverwrites;
        const std::size_t insert_index = overwrite_index + noverwrites;

        if (ninserts > 0U) {
            if (occupied_slots_ + ninserts > num_slots_) {
                return false;
            }

            std::array<std::size_t, kMaxCounterSlots> empties{};
            std::size_t search_from = insert_index;
            for (std::size_t k = ninserts; k > 0U; --k) {
                const std::size_t empty = find_first_empty_slot(search_from);
                if (empty >= xnslots_) {
                    return false;
                }
                empties[k - 1U] = empty;
                search_from = empty + 1U;
            }

            for (std::size_t j = 0U; j + 1U < ninserts; ++j) {
                if (empties[j + 1U] + 1U < empties[j]) {
                    shift_remainders(empties[j + 1U] + 1U, empties[j] - 1U, j + 1U);
                    shift_runends(empties[j + 1U] + 1U, empties[j] - 1U, j + 1U);
                }
            }
            if (insert_index < empties[ninserts - 1U]) {
                shift_remainders(insert_index, empties[ninserts - 1U] - 1U, ninserts);
                shift_runends(insert_index, empties[ninserts - 1U] - 1U, ninserts);
            }

            for (std::size_t i = noverwrites; i + 1U < total_len; ++i) {
                set_runend(overwrite_index + i, false);
            }

            switch (op) {
            case RunEndOp::NewRun:
                set_runend(overwrite_index + total_len - 1U, true);
                break;
            case RunEndOp::AtRunEnd:
                set_runend(overwrite_index + noverwrites - 1U, false);
                set_runend(overwrite_index + total_len - 1U, true);
                break;
            case RunEndOp::MidRun:
                set_runend(overwrite_index + total_len - 1U, false);
                break;
            }

            std::size_t npreceding_empties = 0U;
            const std::size_t start_blk = (bucket_index >> 6) + 1U;
            const std::size_t end_blk = empties[0] >> 6;
            for (std::size_t b = start_blk; b <= end_blk; ++b) {
                while (npreceding_empties < ninserts &&
                       (empties[ninserts - 1U - npreceding_empties] >> 6) < b) {
                    ++npreceding_empties;
                }
                blocks_[b].offset += static_cast<std::uint32_t>(ninserts - npreceding_empties);
            }
        }

        for (std::size_t i = 0U; i < total_len; ++i) {
            set_slot(overwrite_index + i, encoded[i]);
        }

        occupied_slots_ += ninserts;
        return true;
    }

    bool encode_and_insert(RunEndOp op, std::size_t fq, std::size_t overwrite_index,
                           std::uint64_t fr, std::uint64_t new_cnt, std::size_t noverwrites,
                           bool is_new_distinct, std::uint64_t delta_added) noexcept {
        std::array<std::uint64_t, kMaxCounterSlots> buf{};
        std::uint64_t* p = encode_counter(fr, new_cnt, buf.data() + buf.size());
        const auto len = static_cast<std::size_t>((buf.data() + buf.size()) - p);
        if (!insert_replace_slots_and_shift(op, fq, overwrite_index, p, len, noverwrites)) {
            return false;
        }
        if (op == RunEndOp::NewRun) {
            set_occupied(fq, true);
        }
        if (is_new_distinct) {
            ++distinct_elements_;
        }
        add_total_count(delta_added);
        return true;
    }

    bool insert_fp(std::size_t fq, std::uint64_t fr, std::uint64_t count) noexcept {
        if (is_empty(fq)) {
            if (count == 1ULL) {
                if (occupied_slots_ + 1U > num_slots_) {
                    return false;
                }
                set_runend(fq, true);
                set_slot(fq, fr);
                set_occupied(fq, true);
                ++occupied_slots_;
                ++distinct_elements_;
                add_total_count(1ULL);
                return true;
            }
            return encode_and_insert(RunEndOp::NewRun, fq, fq, fr, count, 0U, true, count);
        }

        std::size_t slot = run_start(fq);
        if (!is_occupied(fq)) {
            return encode_and_insert(RunEndOp::NewRun, fq, slot, fr, count, 0U, true, count);
        }

        std::uint64_t cur_rem = 0ULL;
        std::uint64_t cur_cnt = 0ULL;
        std::size_t cur_end = decode_counter(slot, cur_rem, cur_cnt);
        while (cur_rem < fr && !is_runend(cur_end)) {
            slot = cur_end + 1U;
            cur_end = decode_counter(slot, cur_rem, cur_cnt);
        }

        if (cur_rem < fr) {
            return encode_and_insert(RunEndOp::AtRunEnd, fq, cur_end + 1U, fr, count, 0U, true,
                                     count);
        }
        if (cur_rem == fr) {
            const std::uint64_t new_cnt = saturating_add(cur_cnt, count);
            const RunEndOp op = is_runend(cur_end) ? RunEndOp::AtRunEnd : RunEndOp::MidRun;
            return encode_and_insert(op, fq, slot, fr, new_cnt, cur_end - slot + 1U, false,
                                     new_cnt - cur_cnt);
        }
        return encode_and_insert(RunEndOp::MidRun, fq, slot, fr, count, 0U, true, count);
    }

    [[nodiscard]] std::uint64_t count_fp(std::size_t fq, std::uint64_t fr) const noexcept {
        if (!is_occupied(fq)) {
            return 0ULL;
        }
        std::size_t slot = run_start(fq);
        std::uint64_t cur_rem = 0ULL;
        std::uint64_t cur_cnt = 0ULL;
        std::size_t cur_end = 0U;
        do {
            cur_end = decode_counter(slot, cur_rem, cur_cnt);
            if (cur_rem == fr) {
                return cur_cnt;
            }
            if (cur_rem > fr) {
                return 0ULL;
            }
            slot = cur_end + 1U;
        } while (!is_runend(cur_end));

        return 0ULL;
    }

    void remove_replace_slots_and_shift(bool only_item_in_run, std::size_t bucket_index,
                                        std::size_t overwrite_index, const std::uint64_t* encoded,
                                        std::size_t total_len, std::size_t old_len) noexcept {
        for (std::size_t i = 0U; i < total_len; ++i) {
            set_slot(overwrite_index + i, encoded[i]);
        }

        if (is_runend(overwrite_index + old_len - 1U)) {
            if (total_len > 0U) {
                set_runend(overwrite_index + total_len - 1U, true);
            } else if (!only_item_in_run) {
                set_runend(overwrite_index - 1U, true);
            }
        }

        std::size_t current_bucket = bucket_index;
        std::size_t current_slot = overwrite_index + total_len;
        std::size_t current_distance = old_len - total_len;

        while (current_distance > 0U) {
            if (is_runend(current_slot + current_distance - 1U)) {
                do {
                    ++current_bucket;
                } while (current_bucket < current_slot + current_distance &&
                         !is_occupied(current_bucket));
            }

            if (current_bucket <= current_slot) {
                set_slot(current_slot, get_slot(current_slot + current_distance));
                set_runend(current_slot, is_runend(current_slot + current_distance));
                ++current_slot;
            } else if (current_bucket <= current_slot + current_distance) {
                for (std::size_t i = current_slot; i < current_slot + current_distance; ++i) {
                    set_slot(i, 0ULL);
                    set_runend(i, false);
                }
                current_distance = (current_slot + current_distance) - current_bucket;
                current_slot = current_bucket;
            } else {
                current_distance = 0U;
            }
        }

        if (only_item_in_run && total_len == 0U) {
            set_occupied(bucket_index, false);
        }

        if (old_len > total_len) {
            std::size_t blk = bucket_index >> 6;
            while (blk + 1U < blocks_.size()) {
                const std::size_t last_bucket_in_blk = (blk << 6) + 63U;
                const std::size_t re = run_end(last_bucket_in_blk);
                const std::uint32_t new_off =
                    ((re >> 6) == blk) ? 0U : static_cast<std::uint32_t>(re - last_bucket_in_blk);
                if (blocks_[blk + 1U].offset == new_off) {
                    break;
                }
                blocks_[blk + 1U].offset = new_off;
                ++blk;
            }
        }

        occupied_slots_ -= (old_len - total_len);
        if (total_len == 0U) {
            --distinct_elements_;
        }
    }

    bool remove_fp(std::size_t fq, std::uint64_t fr, std::uint64_t count) noexcept {
        if (!is_occupied(fq)) {
            return false;
        }

        std::size_t slot = run_start(fq);
        const std::size_t original_runstart = slot;

        std::uint64_t cur_rem = 0ULL;
        std::uint64_t cur_cnt = 0ULL;
        std::size_t cur_end = decode_counter(slot, cur_rem, cur_cnt);
        while (cur_rem < fr && !is_runend(cur_end)) {
            slot = cur_end + 1U;
            cur_end = decode_counter(slot, cur_rem, cur_cnt);
        }

        if (cur_rem != fr) {
            return false;
        }

        const bool only_item_in_run = (slot == original_runstart) && is_runend(cur_end);
        const std::uint64_t actual_removed = std::min(count, cur_cnt);
        const std::uint64_t new_cnt = cur_cnt - actual_removed;

        std::array<std::uint64_t, kMaxCounterSlots> buf{};
        std::uint64_t* p = encode_counter(fr, new_cnt, buf.data() + buf.size());
        const auto new_len = static_cast<std::size_t>((buf.data() + buf.size()) - p);

        remove_replace_slots_and_shift(only_item_in_run, fq, slot, p, new_len, cur_end - slot + 1U);
        sub_total_count(actual_removed);
        return true;
    }

    struct SortedIterator {
        std::size_t q{0};
        std::size_t slot{0};
        bool done{true};
    };

    [[nodiscard]] std::size_t find_next_occupied(std::size_t q_from) const noexcept {
        if (q_from >= num_slots_) {
            return num_slots_;
        }
        std::size_t blk = q_from >> 6;
        const auto bit = static_cast<std::uint32_t>(q_from & 63U);
        const std::size_t max_blk = (num_slots_ + 63U) >> 6;
        std::uint64_t w = blocks_[blk].occupieds & (~0ULL << bit);
        if (w != 0ULL) {
            const std::size_t idx = (blk << 6) | static_cast<std::size_t>(std::countr_zero(w));
            return (idx < num_slots_) ? idx : num_slots_;
        }
        for (++blk; blk < max_blk; ++blk) {
            w = blocks_[blk].occupieds;
            if (w != 0ULL) {
                const std::size_t idx = (blk << 6) | static_cast<std::size_t>(std::countr_zero(w));
                return (idx < num_slots_) ? idx : num_slots_;
            }
        }
        return num_slots_;
    }

    [[nodiscard]] SortedIterator make_iterator() const noexcept {
        const std::size_t q = find_next_occupied(0U);
        if (q >= num_slots_) {
            return SortedIterator{num_slots_, 0U, true};
        }
        return SortedIterator{q, run_start(q), false};
    }

    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t>
    next_entry(SortedIterator& it) const noexcept {
        std::uint64_t rem = 0ULL;
        std::uint64_t cnt = 0ULL;
        const std::size_t end = decode_counter(it.slot, rem, cnt);
        const std::uint64_t fp = (static_cast<std::uint64_t>(it.q) << r_bits_) | rem;

        if (!is_runend(end)) {
            it.slot = end + 1U;
        } else {
            it.q = find_next_occupied(it.q + 1U);
            if (it.q >= num_slots_) {
                it.done = true;
            } else {
                it.slot = std::max(end + 1U, it.q);
            }
        }
        return {fp, cnt};
    }

    struct SortedAppendBuilder {
        explicit SortedAppendBuilder(CountingQuotientFilter& target) noexcept : target_(target) {}

        CountingQuotientFilter& target_;
        bool has_prev{false};
        std::size_t prev_fq{0};
        std::size_t next_free{0};

        [[nodiscard]] bool append(std::size_t fq, std::uint64_t fr, std::uint64_t cnt) noexcept {
            std::array<std::uint64_t, kMaxCounterSlots> buf{};
            std::uint64_t* p = target_.encode_counter(fr, cnt, buf.data() + buf.size());
            const auto len = static_cast<std::size_t>((buf.data() + buf.size()) - p);
            if (target_.occupied_slots_ + len > target_.num_slots_) {
                return false;
            }

            const std::size_t start = std::max(fq, next_free);
            if (start + len > target_.xnslots_) {
                return false;
            }

            if (has_prev && fq == prev_fq) {
                target_.set_runend(next_free - 1U, false);
            }
            target_.set_occupied(fq, true);
            for (std::size_t i = 0U; i < len; ++i) {
                target_.set_slot(start + i, p[i]);
            }
            const std::size_t end_slot = start + len - 1U;
            target_.set_runend(end_slot, true);

            const std::size_t home_blk = fq >> 6;
            const std::size_t end_blk = end_slot >> 6;
            for (std::size_t b = home_blk + 1U; b <= end_blk; ++b) {
                target_.blocks_[b].offset = static_cast<std::uint32_t>((end_slot + 1U) - (b << 6));
            }

            next_free = end_slot + 1U;
            prev_fq = fq;
            has_prev = true;
            target_.occupied_slots_ += len;
            ++target_.distinct_elements_;
            target_.add_total_count(cnt);
            return true;
        }
    };

    [[nodiscard]] bool try_stream_merge(const CountingQuotientFilter& other,
                                        CountingQuotientFilter& target) const noexcept {
        SortedAppendBuilder builder(target);
        SortedIterator it1 = make_iterator();
        SortedIterator it2 = other.make_iterator();

        using Entry = std::pair<std::uint64_t, std::uint64_t>;
        bool has1 = !it1.done;
        Entry e1 = has1 ? next_entry(it1) : Entry{0U, 0U};
        bool has2 = !it2.done;
        Entry e2 = has2 ? other.next_entry(it2) : Entry{0U, 0U};

        while (has1 && has2) {
            if (e1.first < e2.first) {
                const auto [fq, fr] =
                    detail::split_fingerprint<std::uint64_t>(e1.first, target.r_bits_);
                if (!builder.append(fq, fr, e1.second)) {
                    return false;
                }
                has1 = !it1.done;
                if (has1) {
                    e1 = next_entry(it1);
                }
            } else if (e2.first < e1.first) {
                const auto [fq, fr] =
                    detail::split_fingerprint<std::uint64_t>(e2.first, target.r_bits_);
                if (!builder.append(fq, fr, e2.second)) {
                    return false;
                }
                has2 = !it2.done;
                if (has2) {
                    e2 = other.next_entry(it2);
                }
            } else {
                const auto [fq, fr] =
                    detail::split_fingerprint<std::uint64_t>(e1.first, target.r_bits_);
                const std::uint64_t combined = saturating_add(e1.second, e2.second);
                if (!builder.append(fq, fr, combined)) {
                    return false;
                }
                has1 = !it1.done;
                if (has1) {
                    e1 = next_entry(it1);
                }
                has2 = !it2.done;
                if (has2) {
                    e2 = other.next_entry(it2);
                }
            }
        }

        while (has1) {
            const auto [fq, fr] =
                detail::split_fingerprint<std::uint64_t>(e1.first, target.r_bits_);
            if (!builder.append(fq, fr, e1.second)) {
                return false;
            }
            has1 = !it1.done;
            if (has1) {
                e1 = next_entry(it1);
            }
        }

        while (has2) {
            const auto [fq, fr] =
                detail::split_fingerprint<std::uint64_t>(e2.first, target.r_bits_);
            if (!builder.append(fq, fr, e2.second)) {
                return false;
            }
            has2 = !it2.done;
            if (has2) {
                e2 = other.next_entry(it2);
            }
        }

        return true;
    }
};

} // namespace algoat::sketches

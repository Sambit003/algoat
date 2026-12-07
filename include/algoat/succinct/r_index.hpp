#pragma once

#include "algoat/succinct/detail/sais.hpp"
#include "algoat/succinct/elias_fano.hpp"
#include "algoat/succinct/wavelet_matrix.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace algoat::succinct {

namespace detail {

/// \brief Compact fixed-bit-width packed array of unsigned integers.
class PackedIntVector {
public:
    static constexpr std::size_t kBitsPerWord = 64U;
    static constexpr std::size_t kWordBitMask = kBitsPerWord - 1U;
    static constexpr std::size_t kWordShift = 6U;

    PackedIntVector() = default;

    PackedIntVector(std::size_t count, std::size_t bit_width)
        : size_(count), bit_width_(bit_width) {
        if (size_ == 0 || bit_width_ == 0) {
            size_ = 0;
            bit_width_ = 0;
            mask_ = 0;
            return;
        }
        assert(bit_width_ <= kBitsPerWord);
        mask_ = (bit_width_ == kBitsPerWord) ? ~std::uint64_t{0}
                                             : ((std::uint64_t{1} << bit_width_) - 1U);
        const std::size_t total_bits = size_ * bit_width_;
        // +1 padding word guarantees safe unaligned cross-word shifts
        const std::size_t num_words = (total_bits + kWordBitMask) / kBitsPerWord + 1U;
        words_.assign(num_words, 0ULL);
    }

    void set(std::size_t i, std::size_t value) noexcept {
        assert(i < size_);
        const std::uint64_t v = static_cast<std::uint64_t>(value) & mask_;
        const std::size_t bit_pos = i * bit_width_;
        const std::size_t w_idx = bit_pos >> kWordShift;
        const std::size_t b_off = bit_pos & kWordBitMask;

        words_[w_idx] &= ~(mask_ << b_off);
        words_[w_idx] |= (v << b_off);
        if (b_off + bit_width_ > kBitsPerWord) {
            const std::size_t hi_shift = kBitsPerWord - b_off;
            words_[w_idx + 1U] &= ~(mask_ >> hi_shift);
            words_[w_idx + 1U] |= (v >> hi_shift);
        }
    }

    [[nodiscard]] std::size_t get(std::size_t i) const noexcept {
        assert(i < size_);
        const std::size_t bit_pos = i * bit_width_;
        const std::size_t w_idx = bit_pos >> kWordShift;
        const std::size_t b_off = bit_pos & kWordBitMask;

        std::uint64_t val = words_[w_idx] >> b_off;
        if (b_off + bit_width_ > kBitsPerWord) {
            val |= words_[w_idx + 1U] << (kBitsPerWord - b_off);
        }
        return static_cast<std::size_t>(val & mask_);
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

    [[nodiscard]] bool empty() const noexcept {
        return size_ == 0;
    }

    [[nodiscard]] std::size_t heap_bytes() const noexcept {
        return words_.size() * sizeof(std::uint64_t);
    }

private:
    std::size_t size_{0};
    std::size_t bit_width_{0};
    std::uint64_t mask_{0};
    std::vector<std::uint64_t> words_;
};

} // namespace detail

/// \brief Run-length compressed BWT full-text self-index (Gagie, Navarro, & Prezza, JACM 2020).
/// \details Occupies O(r) space where r is the number of equal-letter runs in BWT(T$),
///          constructed in O(N) time. Supports exact count, locate (via one-sided toehold
///          backward search + Phi), and substring extract over arbitrary 8-bit byte sequences
///          (including 0x00 and 0xFF).
class RIndex {
public:
    RIndex() = default;

    /// \brief Constructs the run-length compressed index from text in O(N) time.
    explicit RIndex(std::string_view text) {
        build(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()),
                                            text.size()));
    }

    /// \brief Constructs the run-length compressed index from a raw byte span in O(N) time.
    explicit RIndex(std::span<const std::uint8_t> text) {
        build(text);
    }

    RIndex(const RIndex&) = default;
    RIndex(RIndex&&) noexcept = default;
    RIndex& operator=(const RIndex&) = default;
    RIndex& operator=(RIndex&&) noexcept = default;
    ~RIndex() = default;

    /// \brief Returns the total number of occurrences of pattern P in the text.
    [[nodiscard]] std::size_t count(std::string_view pattern) const noexcept {
        if (pattern.empty() || n_ == 0) {
            return 0;
        }
        std::size_t lo = 0;
        std::size_t hi = n_ + 1U;
        for (std::size_t k = pattern.size(); k > 0; --k) {
            const auto c = static_cast<std::uint8_t>(pattern[k - 1U]);
            if (!backward_step_range(c, lo, hi)) {
                return 0;
            }
        }
        return hi - lo;
    }

    /// \brief Locates all occurrence offsets in the text (sorted ascending).
    [[nodiscard]] std::vector<std::size_t> locate(std::string_view pattern) const {
        if (pattern.empty() || n_ == 0) {
            return {};
        }

        std::size_t lo = 0;
        std::size_t hi = n_ + 1U;
        std::size_t v = sa_run_ends_.get(r_ - 1U); // SA[hi - 1] = SA[n_]

        for (std::size_t idx = pattern.size(); idx > 0; --idx) {
            const auto c = static_cast<std::uint8_t>(pattern[idx - 1U]);
            const std::size_t prev_hi = hi;
            if (!backward_step_range(c, lo, hi)) {
                return {};
            }

            // One-sided toehold update: maintain v == SA[hi - 1]
            const std::size_t k_r =
                bwt_run_ends_.lower_bound_pos(static_cast<std::uint64_t>(prev_hi - 1U));
            const std::size_t wm_kr = full_to_wm_run(k_r);
            if (k_r != sentinel_run_ && run_heads_.access(wm_kr) == c) {
                assert(v > 0U);
                --v;
            } else {
                const std::size_t prev_c_runs = run_heads_.rank(c, wm_kr);
                assert(prev_c_runs >= 1U);
                const std::size_t wm_run_q = run_heads_.select(c, prev_c_runs);
                const std::size_t run_q = wm_to_full_run(wm_run_q);
                const std::size_t sa_end_q = sa_run_ends_.get(run_q);
                assert(sa_end_q > 0U);
                v = sa_end_q - 1U;
            }
        }

        const std::size_t occ = hi - lo;
        std::vector<std::size_t> positions;
        positions.reserve(occ);
        positions.push_back(v);
        for (std::size_t step = 1U; step < occ; ++step) {
            v = phi(v);
            positions.push_back(v);
        }

        std::sort(positions.begin(), positions.end());
        return positions;
    }

    /// \brief Reconstructs/extracts text substring [pos, pos + length) without raw text.
    [[nodiscard]] std::string extract(std::size_t pos, std::size_t length) const {
        if (length == 0 || n_ == 0 || pos >= n_) {
            return {};
        }
        length = std::min(length, n_ - pos);
        const std::size_t end = pos + length;

        std::size_t curr = get_row_for_pos(end);
        std::string result(length, '\0');
        for (std::size_t i = length; i > 0; --i) {
            const LfStepInfo step = lf_step_with_run(curr);
            result[i - 1U] = static_cast<char>(step.ch);
            curr = step.next_q;
        }
        return result;
    }

    [[nodiscard]] std::size_t text_length() const noexcept {
        return n_;
    }

    [[nodiscard]] std::size_t run_count() const noexcept {
        return r_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        const std::size_t wm_heap = (run_heads_.memory_usage_bytes() > sizeof(run_heads_))
                                        ? (run_heads_.memory_usage_bytes() - sizeof(run_heads_))
                                        : 0U;
        return sizeof(*this) + wm_heap + bwt_run_ends_.memory_usage_bytes() +
               f_run_starts_.memory_usage_bytes() + phi_starts_.memory_usage_bytes() +
               sa_run_ends_.heap_bytes() + phi_pred_sa_end_.heap_bytes() +
               isa_samples_.heap_bytes();
    }

private:
    static constexpr std::size_t kAlphabetSize = 256U;
    static constexpr std::size_t kMinIsaStride = 32U;
    static constexpr std::size_t kCycleWindow = 32U;

    struct RunSpan {
        std::size_t index;
        std::size_t start;
        std::size_t end;
    };

    struct LfStepInfo {
        std::uint8_t ch;
        std::size_t next_q;
        RunSpan run;
    };

    struct CycleRecord {
        std::size_t q;
        RunSpan run;
    };

    std::size_t n_{0};
    std::size_t r_{0};
    std::size_t sentinel_row_{0};
    std::size_t sentinel_run_{0};
    std::size_t isa_stride_{0};

    // Cumulative byte counts in F (C_[0] = 1 for $, C_[kAlphabetSize] = n_ + 1)
    std::array<std::uint64_t, kAlphabetSize + 1U> C_{};

    // Cumulative non-sentinel run counts per byte (C_runs_[kAlphabetSize] = r_ - 1)
    std::array<std::uint64_t, kAlphabetSize + 1U> C_runs_{};

    // Wavelet matrix storing the character head of each non-sentinel BWT run (size r_ - 1)
    WaveletMatrix<std::uint8_t> run_heads_;

    // Elias-Fano compressed inclusive run end positions in full BWT [0, n_] (size r_)
    EliasFanoList bwt_run_ends_;

    // Makinen-Navarro B_F: F-space start positions of non-sentinel runs + sentinel N (size r_)
    EliasFanoList f_run_starts_;

    // Sorted SA values at BWT run starts for O(r) Phi predecessor queries (size r_)
    EliasFanoList phi_starts_;

    // Bit-packed SA values at the end of each BWT run in run order (size r_)
    detail::PackedIntVector sa_run_ends_;

    // For sorted phi_starts_[t] belonging to run k, stores SA[end((k - 1 + r_) % r_)] (size r_)
    detail::PackedIntVector phi_pred_sa_end_;

    // Uniform O(r)-budgeted ISA samples: isa_samples_[k] == ISA[k * isa_stride_]
    detail::PackedIntVector isa_samples_;

    [[nodiscard]] std::size_t full_to_wm_run(std::size_t k) const noexcept {
        return (k <= sentinel_run_) ? k : (k - 1U);
    }

    [[nodiscard]] std::size_t wm_to_full_run(std::size_t wm_idx) const noexcept {
        return (wm_idx < sentinel_run_) ? wm_idx : (wm_idx + 1U);
    }

    [[nodiscard]] RunSpan locate_run(std::size_t pos) const noexcept {
        const std::size_t k = bwt_run_ends_.lower_bound_pos(static_cast<std::uint64_t>(pos));
        const std::size_t run_end = static_cast<std::size_t>(bwt_run_ends_.at(k));
        const std::size_t run_start =
            (k == 0) ? 0U : (static_cast<std::size_t>(bwt_run_ends_.at(k - 1U)) + 1U);
        return RunSpan{k, run_start, run_end};
    }

    [[nodiscard]] std::size_t run_f_base(std::uint8_t c, std::size_t wm_k) const noexcept {
        const std::size_t prev_runs_of_c = run_heads_.rank(c, wm_k);
        return static_cast<std::size_t>(
            f_run_starts_.at(static_cast<std::size_t>(C_runs_[c]) + prev_runs_of_c));
    }

    /// \brief Advances half-open BWT interval [lo, hi) backward by character c.
    [[nodiscard]] bool backward_step_range(std::uint8_t c, std::size_t& lo,
                                           std::size_t& hi) const noexcept {
        if (C_[c] == C_[static_cast<std::size_t>(c) + 1U]) {
            return false;
        }
        lo = c_plus_occ(c, lo);
        hi = c_plus_occ(c, hi);
        return lo < hi;
    }

    /// \brief Evaluates Phi(u) = SA[ISA[u] - 1] in O(r) space (0-based, unshifted).
    [[nodiscard]] std::size_t phi(std::size_t u) const noexcept {
        const std::size_t idx = phi_starts_.lower_bound_pos(static_cast<std::uint64_t>(u) + 1U);
        assert(idx >= 1U && idx <= r_);
        const std::size_t t = idx - 1U;
        const std::size_t u0 = static_cast<std::size_t>(phi_starts_.at(t));
        assert(u0 <= u);
        return phi_pred_sa_end_.get(t) + (u - u0);
    }

    /// \brief Computes (BWT[q], LF(q), run span) for any non-sentinel row q.
    [[nodiscard]] LfStepInfo lf_step_with_run(std::size_t q) const noexcept {
        assert(q != sentinel_row_);
        const RunSpan span = locate_run(q);
        assert(span.index != sentinel_run_);
        const std::size_t wm_k = full_to_wm_run(span.index);
        const std::uint8_t c = run_heads_.access(wm_k);
        const std::size_t f_base = run_f_base(c, wm_k);
        return LfStepInfo{c, f_base + (q - span.start), span};
    }

    /// \brief Attempts to jump multiple full periodic LF run-cycles in O(p) time.
    [[nodiscard]] static bool try_periodic_jump(const std::array<CycleRecord, kCycleWindow>& ring,
                                                std::size_t ring_head, std::size_t ring_len,
                                                std::size_t curr_run_idx, std::size_t target_pos,
                                                std::size_t& q, std::size_t& t) noexcept {
        for (std::size_t p = 1U; p <= ring_len; ++p) {
            const std::size_t h_idx = (ring_head + kCycleWindow - p) % kCycleWindow;
            if (ring[h_idx].run.index != curr_run_idx) {
                continue;
            }

            const std::ptrdiff_t delta =
                static_cast<std::ptrdiff_t>(q) - static_cast<std::ptrdiff_t>(ring[h_idx].q);
            if (delta == 0) {
                continue;
            }

            std::size_t max_m = (t - target_pos) / p;
            const std::size_t abs_delta = static_cast<std::size_t>((delta > 0) ? delta : -delta);
            for (std::size_t off = 0U; off < p && max_m > 0U; ++off) {
                const CycleRecord& rec = ring[(h_idx + off) % kCycleWindow];
                const std::size_t slack =
                    (delta > 0) ? (rec.run.end - rec.q) : (rec.q - rec.run.start);
                max_m = std::min(max_m, slack / abs_delta);
            }
            if (max_m > 0U) {
                q = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(q) +
                                             static_cast<std::ptrdiff_t>(max_m) * delta);
                t -= max_m * p;
                return true;
            }
        }
        return false;
    }

    /// \brief Resolves BWT row ISA[target_pos] via O(r)-budgeted ISA sample + periodic LF walk.
    [[nodiscard]] std::size_t get_row_for_pos(std::size_t target_pos) const noexcept {
        if (target_pos >= n_) {
            return 0U; // Suffix $ (SA[0] == n_)
        }

        std::size_t t = n_;
        std::size_t q = 0U;
        if (!isa_samples_.empty() && isa_stride_ > 0U) {
            const std::size_t sample_idx = (target_pos + isa_stride_ - 1U) / isa_stride_;
            if (sample_idx < isa_samples_.size()) {
                t = sample_idx * isa_stride_;
                q = isa_samples_.get(sample_idx);
            }
        }

        std::array<CycleRecord, kCycleWindow> ring{};
        std::size_t ring_head = 0U;
        std::size_t ring_len = 0U;

        while (t > target_pos) {
            const LfStepInfo step = lf_step_with_run(q);
            if (try_periodic_jump(ring, ring_head, ring_len, step.run.index, target_pos, q, t)) {
                ring_head = 0U;
                ring_len = 0U;
                continue;
            }

            ring[ring_head] = CycleRecord{q, step.run};
            ring_head = (ring_head + 1U) % kCycleWindow;
            if (ring_len < kCycleWindow) {
                ++ring_len;
            }
            q = step.next_q;
            --t;
        }
        return q;
    }

    /// \brief Computes C[c] + Occ(c, pos) for half-open prefix BWT[0..pos), 0 <= pos <= n_ + 1.
    [[nodiscard]] std::size_t c_plus_occ(std::uint8_t c, std::size_t pos) const noexcept {
        const std::size_t total_rows = n_ + 1U;
        if (pos == 0) {
            return static_cast<std::size_t>(C_[c]);
        }
        if (pos >= total_rows) {
            return static_cast<std::size_t>(C_[static_cast<std::size_t>(c) + 1U]);
        }

        const RunSpan span = locate_run(pos);
        const std::size_t wm_k = full_to_wm_run(span.index);
        std::size_t result = run_f_base(c, wm_k);

        if (span.index != sentinel_run_ && pos > span.start) {
            if (run_heads_.access(wm_k) == c) {
                result += (pos - span.start);
            }
        }
        return result;
    }

    void build(std::span<const std::uint8_t> text) {
        n_ = text.size();
        r_ = 0;
        sentinel_row_ = 0;
        sentinel_run_ = 0;
        isa_stride_ = 0;
        C_.fill(0);
        C_runs_.fill(0);

        if (n_ == 0) {
            return;
        }

        const std::size_t total_rows = n_ + 1U;
        std::vector<std::size_t> sa = detail::build_suffix_array_with_sentinel(text);

        std::vector<std::uint8_t> heads;
        std::vector<std::uint64_t> run_ends;
        std::vector<std::size_t> sa_starts;
        std::vector<std::size_t> sa_ends;
        std::array<std::vector<std::uint64_t>, kAlphabetSize> per_char_run_lens;
        std::array<std::uint64_t, kAlphabetSize> char_counts{};

        std::size_t i = 0;
        while (i < total_rows) {
            const std::size_t run_start = i;
            if (sa[i] == 0) {
                sentinel_row_ = i;
                sentinel_run_ = run_ends.size();
                run_ends.push_back(static_cast<std::uint64_t>(i));
                sa_starts.push_back(sa[i]);
                sa_ends.push_back(sa[i]);
                ++i;
            } else {
                const std::uint8_t c = text[sa[i] - 1U];
                ++i;
                while (i < total_rows && sa[i] != 0 && text[sa[i] - 1U] == c) {
                    ++i;
                }
                const std::size_t run_len = i - run_start;
                heads.push_back(c);
                run_ends.push_back(static_cast<std::uint64_t>(i - 1U));
                sa_starts.push_back(sa[run_start]);
                sa_ends.push_back(sa[i - 1U]);
                per_char_run_lens[c].push_back(static_cast<std::uint64_t>(run_len));
                char_counts[c] += static_cast<std::uint64_t>(run_len);
            }
        }

        r_ = run_ends.size();
        assert(r_ >= 2U);
        assert(heads.size() == r_ - 1U);

        // Build C_ and C_runs_
        C_[0] = 1U; // Sentinel $ occupies F[0]
        C_runs_[0] = 0U;
        for (std::size_t c = 0; c < kAlphabetSize; ++c) {
            C_[c + 1U] = C_[c] + char_counts[c];
            C_runs_[c + 1U] = C_runs_[c] + static_cast<std::uint64_t>(per_char_run_lens[c].size());
        }
        assert(C_[kAlphabetSize] == static_cast<std::uint64_t>(total_rows));
        assert(C_runs_[kAlphabetSize] == static_cast<std::uint64_t>(r_ - 1U));

        // Build WaveletMatrix over non-sentinel run heads
        run_heads_ = WaveletMatrix<std::uint8_t>(heads);

        // Build EliasFanoList over inclusive BWT run ends (universe = total_rows)
        {
            EliasFanoEncoder enc(r_, static_cast<std::uint64_t>(total_rows));
            for (const std::uint64_t end_pos : run_ends) {
                enc.push(end_pos);
            }
            bwt_run_ends_ = EliasFanoList(enc.finalize());
        }

        // Build Makinen-Navarro B_F (f_run_starts_, length r_, universe = total_rows + 1)
        {
            EliasFanoEncoder enc(r_, static_cast<std::uint64_t>(total_rows + 1U));
            std::uint64_t f_pos = 1U;
            for (std::size_t c = 0; c < kAlphabetSize; ++c) {
                for (const std::uint64_t len : per_char_run_lens[c]) {
                    enc.push(f_pos);
                    f_pos += len;
                }
            }
            assert(f_pos == static_cast<std::uint64_t>(total_rows));
            enc.push(f_pos); // Sentinel entry at index r_ - 1
            f_run_starts_ = EliasFanoList(enc.finalize());
        }

        // Build bit-packed run-end SA samples
        const std::size_t val_bits =
            std::max<std::size_t>(1U, static_cast<std::size_t>(std::bit_width(n_)));
        sa_run_ends_ = detail::PackedIntVector(r_, val_bits);
        for (std::size_t k = 0; k < r_; ++k) {
            sa_run_ends_.set(k, sa_ends[k]);
        }

        // Build uniform O(r)-budgeted ISA samples for extract(): <= min(r_, ceil(n_/32)) entries
        isa_stride_ = std::max<std::size_t>(kMinIsaStride, (n_ + r_ - 1U) / r_);
        const std::size_t num_isa = (n_ + isa_stride_ - 1U) / isa_stride_;
        isa_samples_ = detail::PackedIntVector(num_isa, val_bits);
        for (std::size_t row = 0; row < total_rows; ++row) {
            const std::size_t text_pos = sa[row];
            if (text_pos < n_ && (text_pos % isa_stride_) == 0U) {
                const std::size_t sample_idx = text_pos / isa_stride_;
                assert(sample_idx < num_isa);
                isa_samples_.set(sample_idx, row);
            }
        }

        // Reuse `sa` buffer in-place to sort run-start SA keys in O(N) time (no O(r log r) sort)
        constexpr std::size_t kNoRun = std::numeric_limits<std::size_t>::max();
        std::fill(sa.begin(), sa.end(), kNoRun);
        for (std::size_t k = 0; k < r_; ++k) {
            sa[sa_starts[k]] = k;
        }

        {
            EliasFanoEncoder enc(r_, static_cast<std::uint64_t>(total_rows));
            phi_pred_sa_end_ = detail::PackedIntVector(r_, val_bits);
            std::size_t sorted_idx = 0;
            for (std::size_t start_sa = 0; start_sa < total_rows; ++start_sa) {
                const std::size_t run_idx = sa[start_sa];
                if (run_idx != kNoRun) {
                    enc.push(static_cast<std::uint64_t>(start_sa));
                    const std::size_t prev_run = (run_idx == 0) ? (r_ - 1U) : (run_idx - 1U);
                    phi_pred_sa_end_.set(sorted_idx++, sa_ends[prev_run]);
                }
            }
            assert(sorted_idx == r_);
            phi_starts_ = EliasFanoList(enc.finalize());
        }
    }
};

} // namespace algoat::succinct

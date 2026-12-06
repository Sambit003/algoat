#pragma once

#include "algoat/succinct/rank_select.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace algoat::succinct {

namespace detail {

inline constexpr std::size_t kBitsPerByte = 8U;
inline constexpr std::size_t kByteMask = 7U;
inline constexpr std::size_t kBitsPerWord = 64U;
inline constexpr std::size_t kWordShift = 6U;
inline constexpr std::size_t kWordMask = 63U;

/// \brief Precomputed LSB-first byte lookup tables (5.12 KB) for in-block BP scanning.
/// \details Bit k (0 <= k <= 7) represents parenthesis at offset +k (`1` = '(', `0` = ')').
struct BPByteTables {
    std::array<int8_t, 256> delta{};
    std::array<int8_t, 256> fwd_min{};
    std::array<uint8_t, 256> fwd_min_pos{};
    std::array<std::array<uint8_t, kBitsPerByte>, 256> fwd_search{};
    std::array<uint8_t, 256> bwd_min_drop{};
    std::array<std::array<uint8_t, kBitsPerByte>, 256> bwd_search{};

    constexpr BPByteTables() noexcept {
        for (std::size_t b = 0; b < 256U; ++b) {
            fwd_search[b].fill(static_cast<uint8_t>(kBitsPerByte));
            bwd_search[b].fill(static_cast<uint8_t>(kBitsPerByte));

            int cur = 0;
            int min_val = 9;
            uint8_t min_pos = 0;
            for (std::size_t k = 0; k < kBitsPerByte; ++k) {
                cur += (((b >> k) & 1U) != 0U) ? 1 : -1;
                if (cur < min_val) {
                    min_val = cur;
                    min_pos = static_cast<uint8_t>(k);
                }
                if (cur < 0) {
                    const std::size_t drop_idx = static_cast<std::size_t>(-cur - 1);
                    if (fwd_search[b][drop_idx] == kBitsPerByte) {
                        fwd_search[b][drop_idx] = static_cast<uint8_t>(k);
                    }
                }
            }
            delta[b] = static_cast<int8_t>(cur);
            fwd_min[b] = static_cast<int8_t>(min_val);
            fwd_min_pos[b] = min_pos;

            int cur_drop = 0;
            int max_drop = 0;
            for (int k = 7; k >= 0; --k) {
                if (cur_drop >= 0 && cur_drop < static_cast<int>(kBitsPerByte)) {
                    const std::size_t drop_idx = static_cast<std::size_t>(cur_drop);
                    if (bwd_search[b][drop_idx] == kBitsPerByte) {
                        bwd_search[b][drop_idx] = static_cast<uint8_t>(k);
                    }
                }
                if (cur_drop > max_drop) {
                    max_drop = cur_drop;
                }
                cur_drop += (((b >> static_cast<unsigned>(k)) & 1U) != 0U) ? 1 : -1;
            }
            bwd_min_drop[b] = static_cast<uint8_t>(max_drop);
        }
    }
};

inline constexpr BPByteTables kBPByteTables{};

[[nodiscard]] inline bool bit_at_word(std::span<const uint64_t> words, std::size_t pos) noexcept {
    return ((words[pos >> kWordShift] >> (pos & kWordMask)) & 1ULL) != 0ULL;
}

[[nodiscard]] inline uint8_t byte_at_word(std::span<const uint64_t> words,
                                          std::size_t pos) noexcept {
    return static_cast<uint8_t>(words[pos >> kWordShift] >> (pos & kWordMask));
}

} // namespace detail

/// \brief Level-Order Unary Degree Sequence (LOUDS) succinct ordinal tree (Jacobson, FOCS 1989).
/// \details Encodes an N-node ordered tree using a super-root prefix `10` followed by `1^{d_v} 0`
///          for each node v in breadth-first order (2N + 1 bits total). Nodes are indexed by their
///          0-based BFS ID in [0, N) with root == 0.
class LOUDSTree {
public:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    LOUDSTree() = default;

    /// \brief Encodes node degrees in breadth-first order.
    /// \param degrees Span of out-degrees in BFS order (empty span constructs an empty tree).
    /// \throws std::invalid_argument If a non-empty sequence is not a valid single-rooted tree.
    explicit LOUDSTree(std::span<const std::size_t> degrees) {
        const std::size_t n = degrees.size();
        if (n == 0) {
            return;
        }
        if (n > (std::numeric_limits<std::size_t>::max() - 2U) / 2U) {
            throw std::invalid_argument("LOUDSTree: tree size exceeds bitvector capacity");
        }

        std::size_t sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (degrees[i] > (n - 1U) - sum) {
                throw std::invalid_argument("LOUDSTree: sum of degrees exceeds n - 1");
            }
            sum += degrees[i];
            if (i + 1U < n && sum < i + 1U) {
                throw std::invalid_argument(
                    "LOUDSTree: disconnected forest (BFS frontier exhausted early)");
            }
        }
        if (sum != n - 1U) {
            throw std::invalid_argument("LOUDSTree: sum of degrees must equal n - 1");
        }

        const std::size_t total_bits = (2U * n) + 1U;
        const std::size_t num_words = (total_bits + detail::kWordMask) / detail::kBitsPerWord;
        std::vector<uint64_t> words(num_words, 0ULL);

        // Super-root `10`: bit 0 = 1, bit 1 = 0.
        words[0] |= 1ULL;
        std::size_t bit_pos = 2U;

        for (std::size_t d : degrees) {
            std::size_t rem = d;
            while (rem > 0) {
                const std::size_t word_idx = bit_pos >> detail::kWordShift;
                const std::size_t bit_off = bit_pos & detail::kWordMask;
                const std::size_t avail = detail::kBitsPerWord - bit_off;
                const std::size_t take = (rem < avail) ? rem : avail;
                const uint64_t mask =
                    (take == detail::kBitsPerWord) ? ~0ULL : (((1ULL << take) - 1ULL) << bit_off);
                words[word_idx] |= mask;
                bit_pos += take;
                rem -= take;
            }
            // Terminating 0-bit is already cleared in words.
            ++bit_pos;
        }

        bitvector_ = RankSelectBitVector(std::span<const uint64_t>{words}, total_bits);
        nodes_ = n;
    }

    /// \brief Returns the 0-based BFS ID of the first child of node_idx, or npos if leaf/invalid.
    [[nodiscard]] std::size_t first_child(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        const std::size_t z = bitvector_.select0(node_idx + 1U);
        return bitvector_.access(z + 1U) ? (z - node_idx) : npos;
    }

    /// \brief Returns the 0-based BFS ID of the next sibling of node_idx, or npos if none/invalid.
    [[nodiscard]] std::size_t next_sibling(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        const std::size_t p = bitvector_.select1(node_idx + 1U);
        return bitvector_.access(p + 1U) ? (node_idx + 1U) : npos;
    }

    /// \brief Returns the 0-based BFS ID of the parent of node_idx, or npos if root/invalid.
    [[nodiscard]] std::size_t parent(std::size_t node_idx) const noexcept {
        if (node_idx == 0 || node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        return bitvector_.select1(node_idx + 1U) - node_idx - 1U;
    }

    /// \brief Returns the out-degree (number of children) of node_idx, or 0 if invalid.
    [[nodiscard]] std::size_t degree(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return 0;
        }
        return bitvector_.select0(node_idx + 2U) - bitvector_.select0(node_idx + 1U) - 1U;
    }

    [[nodiscard]] std::size_t node_count() const noexcept {
        return nodes_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return sizeof(*this) + bitvector_.size_in_bytes();
    }

private:
    RankSelectBitVector bitvector_; // Broadword Poppy Rank/Select engine
    std::size_t nodes_{0};
};

/// \brief Balanced Parentheses (BP) succinct ordinal tree (Munro & Raman, SICOMP 2001/2002;
///        Navarro & Sadakane, ACM TALG 2014).
/// \details Encodes an N-node ordered tree as a 2N-bit Euler tour sequence (`(` = 1, `)` = 0)
///          indexed by a flat 16-ary absolute min-only rmM-tree (1024-bit leaf blocks, 16384-bit
///          superblocks) and a Level-1 superblock Sparse Table for O(1) RMQ / LCA queries.
///          Parenthesis primitives (`find_close`, `find_open`) take 0-based bit indices in [0, 2N);
///          tree navigation methods take 0-based DFS preorder node IDs in [0, N) with root == 0.
class BPTree {
public:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    BPTree() = default;

    /// \brief Constructs a succinct BP tree from an Euler tour balanced parenthesis sequence.
    /// \param parentheses Balanced sequence of '(' and ')' (empty view constructs an empty tree).
    /// \throws std::invalid_argument If non-empty input is malformed, unbalanced, or a forest.
    explicit BPTree(std::string_view parentheses) {
        const std::size_t len = parentheses.size();
        if (len == 0) {
            return;
        }
        if ((len & 1U) != 0U) {
            throw std::invalid_argument("BPTree: parentheses length must be even");
        }
        if (len > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::invalid_argument("BPTree: parentheses length exceeds supported capacity");
        }

        const std::size_t num_words = (len + detail::kWordMask) / detail::kBitsPerWord;
        std::vector<uint64_t> words(num_words, 0ULL);

        int64_t running_excess = 0;
        for (std::size_t i = 0; i < len; ++i) {
            const char ch = parentheses[i];
            if (ch == '(') {
                words[i >> detail::kWordShift] |= (1ULL << (i & detail::kWordMask));
                ++running_excess;
            } else if (ch == ')') {
                --running_excess;
                if (running_excess < 0) {
                    throw std::invalid_argument("BPTree: unbalanced closing parenthesis");
                }
                if (running_excess == 0 && i + 1U < len) {
                    throw std::invalid_argument(
                        "BPTree: sequence represents a forest rather than a single-rooted tree");
                }
            } else {
                throw std::invalid_argument("BPTree: sequence may only contain '(' and ')'");
            }
        }
        if (running_excess != 0) {
            throw std::invalid_argument("BPTree: unclosed opening parenthesis");
        }

        bp_bits_ = RankSelectBitVector(std::span<const uint64_t>{words}, len);
        nodes_ = len / 2U;
        build_rmm_and_rmq();
    }

    /// \brief Returns matching ')' bit index for '(' at open_idx, or npos if invalid.
    [[nodiscard]] std::size_t find_close(std::size_t open_idx) const noexcept {
        const std::size_t len = bp_bits_.num_bits();
        if (open_idx >= len || !bp_bits_.access(open_idx)) [[unlikely]] {
            return npos;
        }
        const int32_t start_excess = excess_inclusive(open_idx);
        return fwd_search(open_idx, start_excess, start_excess - 1);
    }

    /// \brief Returns matching '(' bit index for ')' at close_idx, or npos if invalid.
    [[nodiscard]] std::size_t find_open(std::size_t close_idx) const noexcept {
        const std::size_t len = bp_bits_.num_bits();
        if (close_idx >= len || bp_bits_.access(close_idx)) [[unlikely]] {
            return npos;
        }
        const int32_t target = excess_inclusive(close_idx);
        // Since B[close_idx] == ')', E(close_idx - 1) == target + 1.
        const int64_t res = bwd_search(close_idx, target + 1, target);
        return (res >= -1) ? static_cast<std::size_t>(res + 1) : npos;
    }

    /// \brief Returns 0-based DFS preorder ID of parent of node_idx, or npos if root/invalid.
    [[nodiscard]] std::size_t parent(std::size_t node_idx) const noexcept {
        if (node_idx == 0 || node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        const std::size_t open_idx = bp_bits_.select1(node_idx + 1U);
        const int32_t open_excess = excess_of_open_node(node_idx, open_idx);
        // Since B[open_idx] == '(', E(open_idx - 1) == open_excess - 1; target is open_excess - 2.
        const int64_t res = bwd_search(open_idx, open_excess - 1, open_excess - 2);
        return (res >= -1)
                   ? static_cast<std::size_t>(bp_bits_.rank1(static_cast<std::size_t>(res + 1)))
                   : npos;
    }

    /// \brief Returns 0-based DFS preorder ID of first child of node_idx, or npos if leaf/invalid.
    [[nodiscard]] std::size_t first_child(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        const std::size_t open_idx = bp_bits_.select1(node_idx + 1U);
        return (open_idx + 1U < bp_bits_.num_bits() && bp_bits_.access(open_idx + 1U))
                   ? (node_idx + 1U)
                   : npos;
    }

    /// \brief Returns 0-based DFS preorder ID of next sibling of node_idx, or npos if none/invalid.
    [[nodiscard]] std::size_t next_sibling(std::size_t node_idx) const noexcept {
        if (node_idx == 0 || node_idx >= nodes_) [[unlikely]] {
            return npos;
        }
        const std::size_t open_idx = bp_bits_.select1(node_idx + 1U);
        const int32_t open_excess = excess_of_open_node(node_idx, open_idx);
        const std::size_t close_idx = fwd_search(open_idx, open_excess, open_excess - 1);
        if (close_idx == npos || close_idx + 1U >= bp_bits_.num_bits() ||
            !bp_bits_.access(close_idx + 1U)) {
            return npos;
        }
        return node_idx + ((close_idx - open_idx + 1U) / 2U);
    }

    /// \brief Returns number of nodes in the subtree rooted at node_idx, or 0 if invalid.
    [[nodiscard]] std::size_t subtree_size(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return 0;
        }
        const std::size_t open_idx = bp_bits_.select1(node_idx + 1U);
        const int32_t open_excess = excess_of_open_node(node_idx, open_idx);
        const std::size_t close_idx = fwd_search(open_idx, open_excess, open_excess - 1);
        return (close_idx != npos) ? ((close_idx - open_idx + 1U) / 2U) : 0U;
    }

    /// \brief Returns 0-based depth of node_idx (root == 0), or 0 if invalid.
    [[nodiscard]] std::size_t depth(std::size_t node_idx) const noexcept {
        if (node_idx >= nodes_) [[unlikely]] {
            return 0;
        }
        const std::size_t open_idx = bp_bits_.select1(node_idx + 1U);
        // rank1(open_idx + 1) == node_idx + 1 => depth = (2*(node_idx+1) - (open_idx+1)) - 1
        return (2U * node_idx) - open_idx;
    }

    /// \brief Returns 0-based DFS preorder ID of lowest common ancestor of u and v, or npos.
    [[nodiscard]] std::size_t lca(std::size_t u, std::size_t v) const noexcept {
        if (u >= nodes_ || v >= nodes_) [[unlikely]] {
            return npos;
        }
        if (u == v) {
            return u;
        }
        if (u > v) {
            std::swap(u, v);
        }
        const std::size_t open_u = bp_bits_.select1(u + 1U);
        const std::size_t open_v = bp_bits_.select1(v + 1U);
        if (open_v == open_u + 1U) {
            return u;
        }
        const std::size_t m = rmq(open_u, open_v - 1U);
        if (m == open_u) {
            return u;
        }
        const std::size_t lca_open = enclose_open(m + 1U);
        return (lca_open != npos) ? static_cast<std::size_t>(bp_bits_.rank1(lca_open)) : npos;
    }

    [[nodiscard]] std::size_t node_count() const noexcept {
        return nodes_;
    }

    [[nodiscard]] std::size_t size_in_bytes() const noexcept {
        return sizeof(*this) + bp_bits_.size_in_bytes() +
               (min_excess_rmq_.size() * sizeof(int32_t)) +
               (level_offsets_.size() * sizeof(std::size_t)) +
               (sb_sparse_table_.size() * sizeof(uint32_t));
    }

private:
    static constexpr std::size_t kBlockBits = 1024;
    static constexpr std::size_t kBlockShift = 10;
    static constexpr std::size_t kArity = 16;
    static constexpr std::size_t kArityShift = 4;
    static constexpr int64_t kBwdNotFound = -2;

    RankSelectBitVector bp_bits_;
    std::vector<int32_t> min_excess_rmq_;    // Flat k-ary rmM-tree of block minimum excess values
    std::vector<std::size_t> level_offsets_; // Start offsets per level (+ total size sentinel)
    std::vector<uint32_t> sb_sparse_table_;  // Level-1 superblock RMQ sparse table
    std::size_t num_leaves_{0};
    std::size_t num_superblocks_{0};
    std::size_t nodes_{0};

    [[nodiscard]] static int32_t excess_of_open_node(std::size_t node_idx,
                                                     std::size_t open_idx) noexcept {
        return static_cast<int32_t>((2 * static_cast<int64_t>(node_idx + 1U)) -
                                    static_cast<int64_t>(open_idx + 1U));
    }

    [[nodiscard]] int32_t excess_inclusive(std::size_t pos) const noexcept {
        const int64_t r1 = static_cast<int64_t>(bp_bits_.rank1(pos + 1U));
        return static_cast<int32_t>((2 * r1) - static_cast<int64_t>(pos + 1U));
    }

    [[nodiscard]] int32_t excess_exclusive(std::size_t pos) const noexcept {
        if (pos == 0) {
            return 0;
        }
        const int64_t r1 = static_cast<int64_t>(bp_bits_.rank1(pos));
        return static_cast<int32_t>((2 * r1) - static_cast<int64_t>(pos));
    }

    void build_rmm_and_rmq() {
        const std::size_t len = bp_bits_.num_bits();
        const std::span<const uint64_t> words = bp_bits_.words();
        num_leaves_ = (len + kBlockBits - 1U) >> kBlockShift;

        // Compute level offsets bottom-up: level 0 = leaves, level 1 = superblocks, ...
        level_offsets_.clear();
        std::size_t total_nodes = 0;
        std::size_t count = num_leaves_;
        while (true) {
            level_offsets_.push_back(total_nodes);
            total_nodes += count;
            if (count <= 1U) {
                break;
            }
            count = (count + kArity - 1U) >> kArityShift;
        }
        level_offsets_.push_back(total_nodes);

        min_excess_rmq_.assign(total_nodes, std::numeric_limits<int32_t>::max());

        // Populate Level 0 (1024-bit leaf blocks) with strict clamping to len.
        int32_t cur_excess = 0;
        for (std::size_t b = 0; b < num_leaves_; ++b) {
            const std::size_t start = b << kBlockShift;
            const std::size_t end = std::min(start + kBlockBits, len);
            int32_t block_min = std::numeric_limits<int32_t>::max();
            std::size_t p = start;

            while (p + detail::kBitsPerByte <= end) {
                const uint8_t byte_val = detail::byte_at_word(words, p);
                const int32_t cand = cur_excess + detail::kBPByteTables.fwd_min[byte_val];
                if (cand < block_min) {
                    block_min = cand;
                }
                cur_excess += detail::kBPByteTables.delta[byte_val];
                p += detail::kBitsPerByte;
            }
            while (p < end) {
                cur_excess += detail::bit_at_word(words, p) ? 1 : -1;
                if (cur_excess < block_min) {
                    block_min = cur_excess;
                }
                ++p;
            }
            min_excess_rmq_[b] = block_min;
        }

        // Populate internal k-ary levels bottom-up.
        const std::size_t num_levels = level_offsets_.size() - 1U;
        for (std::size_t lvl = 1; lvl < num_levels; ++lvl) {
            const std::size_t child_off = level_offsets_[lvl - 1U];
            const std::size_t child_cnt = level_offsets_[lvl] - child_off;
            const std::size_t cur_off = level_offsets_[lvl];
            const std::size_t cur_cnt = level_offsets_[lvl + 1U] - cur_off;

            for (std::size_t i = 0; i < cur_cnt; ++i) {
                const std::size_t c_begin = i << kArityShift;
                const std::size_t c_end = std::min(c_begin + kArity, child_cnt);
                int32_t mn = min_excess_rmq_[child_off + c_begin];
                for (std::size_t c = c_begin + 1U; c < c_end; ++c) {
                    const int32_t val = min_excess_rmq_[child_off + c];
                    if (val < mn) {
                        mn = val;
                    }
                }
                min_excess_rmq_[cur_off + i] = mn;
            }
        }

        num_superblocks_ = (num_leaves_ + kArity - 1U) >> kArityShift;

        // Build Level-1 superblock Sparse Table for O(1) range minimum queries across superblocks.
        sb_sparse_table_.clear();
        if (num_superblocks_ > 1U) {
            const std::size_t sb_off = level_offsets_[1];
            const std::size_t k_levels = static_cast<std::size_t>(std::bit_width(num_superblocks_));
            sb_sparse_table_.resize(k_levels * num_superblocks_);

            for (std::size_t i = 0; i < num_superblocks_; ++i) {
                sb_sparse_table_[i] = static_cast<uint32_t>(i);
            }
            for (std::size_t k = 1; k < k_levels; ++k) {
                const std::size_t half = std::size_t{1} << (k - 1U);
                const std::size_t span = half << 1U;
                const std::size_t prev_row = (k - 1U) * num_superblocks_;
                const std::size_t cur_row = k * num_superblocks_;
                for (std::size_t i = 0; i + span <= num_superblocks_; ++i) {
                    const uint32_t a = sb_sparse_table_[prev_row + i];
                    const uint32_t b = sb_sparse_table_[prev_row + i + half];
                    sb_sparse_table_[cur_row + i] =
                        (min_excess_rmq_[sb_off + a] <= min_excess_rmq_[sb_off + b]) ? a : b;
                }
            }
        }
    }

    struct ExcessMin {
        int32_t val;
        std::size_t pos;
    };

    [[nodiscard]] static std::size_t fwd_probe_byte(uint8_t b, std::size_t pos, int32_t& cur_excess,
                                                    int32_t target) noexcept {
        if (cur_excess + detail::kBPByteTables.fwd_min[b] <= target) {
            const std::size_t drop_idx = static_cast<std::size_t>(cur_excess - target - 1);
            return pos + detail::kBPByteTables.fwd_search[b][drop_idx];
        }
        cur_excess += detail::kBPByteTables.delta[b];
        return npos;
    }

    [[nodiscard]] static int64_t bwd_probe_byte(uint8_t b, std::size_t byte_base,
                                                int32_t& cur_excess, int32_t target) noexcept {
        const int32_t drop = cur_excess - target;
        if (drop <= static_cast<int32_t>(detail::kBPByteTables.bwd_min_drop[b])) {
            return static_cast<int64_t>(
                byte_base + detail::kBPByteTables.bwd_search[b][static_cast<std::size_t>(drop)]);
        }
        cur_excess -= detail::kBPByteTables.delta[b];
        return kBwdNotFound;
    }

    static void rmq_probe_byte(uint8_t b, std::size_t pos, int32_t& cur_excess, int32_t& best_val,
                               std::size_t& best_pos) noexcept {
        const int32_t cand = cur_excess + detail::kBPByteTables.fwd_min[b];
        if (cand < best_val) {
            best_val = cand;
            best_pos = pos + detail::kBPByteTables.fwd_min_pos[b];
        }
        cur_excess += detail::kBPByteTables.delta[b];
    }

    void scan_min_leaf_range(std::size_t begin_leaf, std::size_t end_leaf, int32_t& best_val,
                             std::size_t& best_leaf) const noexcept {
        for (std::size_t b = begin_leaf; b < end_leaf; ++b) {
            if (min_excess_rmq_[b] < best_val) {
                best_val = min_excess_rmq_[b];
                best_leaf = b;
            }
        }
    }

    [[nodiscard]] std::size_t enclose_open(std::size_t open_idx) const noexcept {
        if (open_idx == 0) {
            return npos;
        }
        const int32_t open_excess = excess_inclusive(open_idx);
        const int64_t res = bwd_search(open_idx, open_excess - 1, open_excess - 2);
        return (res >= -1) ? static_cast<std::size_t>(res + 1) : npos;
    }

    [[nodiscard]] ExcessMin rmq_leaf(std::size_t l, std::size_t r) const noexcept {
        const std::span<const uint64_t> words = bp_bits_.words();
        const std::size_t end_excl = r + 1U;
        int32_t cur_excess = excess_exclusive(l);
        int32_t best_val = std::numeric_limits<int32_t>::max();
        std::size_t best_pos = l;
        std::size_t p = l;

        while (p < end_excl && (p & detail::kByteMask) != 0U) {
            cur_excess += detail::bit_at_word(words, p) ? 1 : -1;
            if (cur_excess < best_val) {
                best_val = cur_excess;
                best_pos = p;
            }
            ++p;
        }

        while (p + detail::kBitsPerByte <= end_excl && (p & detail::kWordMask) != 0U) {
            rmq_probe_byte(detail::byte_at_word(words, p), p, cur_excess, best_val, best_pos);
            p += detail::kBitsPerByte;
        }

        while (p + detail::kBitsPerWord <= end_excl) {
            const uint64_t w = words[p >> detail::kWordShift];
            const int32_t ones = std::popcount(w);
            const int32_t zeros = static_cast<int32_t>(detail::kBitsPerWord) - ones;
            if (static_cast<int64_t>(cur_excess) - zeros >= best_val) {
                cur_excess += (2 * ones) - static_cast<int32_t>(detail::kBitsPerWord);
                p += detail::kBitsPerWord;
                continue;
            }
            for (unsigned shift = 0; shift < detail::kBitsPerWord; shift += detail::kBitsPerByte) {
                rmq_probe_byte(static_cast<uint8_t>(w >> shift), p + shift, cur_excess, best_val,
                               best_pos);
            }
            p += detail::kBitsPerWord;
        }

        while (p + detail::kBitsPerByte <= end_excl) {
            rmq_probe_byte(detail::byte_at_word(words, p), p, cur_excess, best_val, best_pos);
            p += detail::kBitsPerByte;
        }

        while (p < end_excl) {
            cur_excess += detail::bit_at_word(words, p) ? 1 : -1;
            if (cur_excess < best_val) {
                best_val = cur_excess;
                best_pos = p;
            }
            ++p;
        }

        return ExcessMin{best_val, best_pos};
    }

    [[nodiscard]] uint32_t rmq_superblocks(std::size_t sb_l, std::size_t sb_r) const noexcept {
        const std::size_t len = sb_r - sb_l + 1U;
        const std::size_t k = static_cast<std::size_t>(std::bit_width(len) - 1);
        const std::size_t row = k * num_superblocks_;
        const uint32_t a = sb_sparse_table_[row + sb_l];
        const uint32_t b = sb_sparse_table_[row + sb_r + 1U - (std::size_t{1} << k)];
        const std::size_t sb_off = level_offsets_[1];
        return (min_excess_rmq_[sb_off + a] <= min_excess_rmq_[sb_off + b]) ? a : b;
    }

    [[nodiscard]] std::size_t rmq(std::size_t l, std::size_t r) const noexcept {
        if (l == r) {
            return l;
        }
        const std::size_t b_l = l >> kBlockShift;
        const std::size_t b_r = r >> kBlockShift;
        if (b_l == b_r) {
            return rmq_leaf(l, r).pos;
        }

        const ExcessMin left = rmq_leaf(l, ((b_l + 1U) << kBlockShift) - 1U);
        const ExcessMin right = rmq_leaf(b_r << kBlockShift, r);

        int32_t best_mid_val = std::numeric_limits<int32_t>::max();
        std::size_t best_mid_leaf = npos;

        const std::size_t s_l = b_l >> kArityShift;
        const std::size_t s_r = b_r >> kArityShift;

        if (s_r <= s_l + 1U) {
            scan_min_leaf_range(b_l + 1U, b_r, best_mid_val, best_mid_leaf);
        } else {
            scan_min_leaf_range(b_l + 1U, (s_l + 1U) << kArityShift, best_mid_val, best_mid_leaf);

            const uint32_t win_sb = rmq_superblocks(s_l + 1U, s_r - 1U);
            const int32_t sb_val = min_excess_rmq_[level_offsets_[1] + win_sb];
            if (sb_val < best_mid_val) {
                const std::size_t sb_leaf_start = static_cast<std::size_t>(win_sb) << kArityShift;
                for (std::size_t b = sb_leaf_start; b < sb_leaf_start + kArity; ++b) {
                    if (min_excess_rmq_[b] == sb_val) {
                        best_mid_val = sb_val;
                        best_mid_leaf = b;
                        break;
                    }
                }
            }

            scan_min_leaf_range(s_r << kArityShift, b_r, best_mid_val, best_mid_leaf);
        }

        if (best_mid_leaf != npos && best_mid_val < left.val && best_mid_val <= right.val) {
            const std::size_t leaf_start = best_mid_leaf << kBlockShift;
            return rmq_leaf(leaf_start, leaf_start + kBlockBits - 1U).pos;
        }
        return (left.val <= right.val) ? left.pos : right.pos;
    }

    [[nodiscard]] std::size_t fwd_scan_leaf(std::size_t start_pos, std::size_t end_pos_excl,
                                            int32_t cur_excess, int32_t target) const noexcept {
        const std::span<const uint64_t> words = bp_bits_.words();
        std::size_t p = start_pos;

        while (p < end_pos_excl && (p & detail::kByteMask) != 0U) {
            cur_excess += detail::bit_at_word(words, p) ? 1 : -1;
            if (cur_excess == target) {
                return p;
            }
            ++p;
        }

        while (p + detail::kBitsPerByte <= end_pos_excl && (p & detail::kWordMask) != 0U) {
            const std::size_t hit =
                fwd_probe_byte(detail::byte_at_word(words, p), p, cur_excess, target);
            if (hit != npos) {
                return hit;
            }
            p += detail::kBitsPerByte;
        }

        while (p + detail::kBitsPerWord <= end_pos_excl) {
            const uint64_t w = words[p >> detail::kWordShift];
            const int32_t ones = std::popcount(w);
            const int32_t zeros = static_cast<int32_t>(detail::kBitsPerWord) - ones;
            if (cur_excess - zeros > target) {
                cur_excess += (2 * ones) - static_cast<int32_t>(detail::kBitsPerWord);
                p += detail::kBitsPerWord;
                continue;
            }
            for (unsigned shift = 0; shift < detail::kBitsPerWord; shift += detail::kBitsPerByte) {
                const std::size_t hit =
                    fwd_probe_byte(static_cast<uint8_t>(w >> shift), p + shift, cur_excess, target);
                if (hit != npos) {
                    return hit;
                }
            }
            p += detail::kBitsPerWord;
        }

        while (p + detail::kBitsPerByte <= end_pos_excl) {
            const std::size_t hit =
                fwd_probe_byte(detail::byte_at_word(words, p), p, cur_excess, target);
            if (hit != npos) {
                return hit;
            }
            p += detail::kBitsPerByte;
        }

        while (p < end_pos_excl) {
            cur_excess += detail::bit_at_word(words, p) ? 1 : -1;
            if (cur_excess == target) {
                return p;
            }
            ++p;
        }

        return npos;
    }

    [[nodiscard]] std::size_t fwd_search(std::size_t start_idx, int32_t start_excess,
                                         int32_t target) const noexcept {
        const std::size_t len = bp_bits_.num_bits();
        if (start_idx + 1U >= len) {
            return npos;
        }

        const std::size_t leaf = start_idx >> kBlockShift;
        const std::size_t leaf_end = std::min((leaf + 1U) << kBlockShift, len);

        const std::size_t local = fwd_scan_leaf(start_idx + 1U, leaf_end, start_excess, target);
        if (local != npos) {
            return local;
        }

        const std::size_t num_levels = level_offsets_.size() - 1U;
        std::size_t lvl = 0;
        std::size_t idx = leaf;
        bool found = false;

        while (lvl < num_levels) {
            const std::size_t off = level_offsets_[lvl];
            const std::size_t cnt = level_offsets_[lvl + 1U] - off;
            const std::size_t group_end = std::min((idx | (kArity - 1U)) + 1U, cnt);
            for (std::size_t s = idx + 1U; s < group_end; ++s) {
                if (min_excess_rmq_[off + s] <= target) {
                    idx = s;
                    found = true;
                    break;
                }
            }
            if (found) {
                break;
            }
            idx >>= kArityShift;
            ++lvl;
        }

        if (!found) {
            return npos;
        }

        while (lvl > 0) {
            --lvl;
            const std::size_t off = level_offsets_[lvl];
            const std::size_t cnt = level_offsets_[lvl + 1U] - off;
            const std::size_t c_begin = idx << kArityShift;
            const std::size_t c_end = std::min(c_begin + kArity, cnt);
            for (std::size_t c = c_begin; c < c_end; ++c) {
                if (min_excess_rmq_[off + c] <= target) {
                    idx = c;
                    break;
                }
            }
        }

        const std::size_t target_start = idx << kBlockShift;
        const std::size_t target_end = std::min(target_start + kBlockBits, len);
        const int32_t entry_excess = excess_exclusive(target_start);
        return fwd_scan_leaf(target_start, target_end, entry_excess, target);
    }

    [[nodiscard]] int64_t bwd_scan_leaf(std::size_t start_pos, std::size_t block_start,
                                        int32_t& cur_excess, int32_t target) const noexcept {
        if (cur_excess == target) {
            return static_cast<int64_t>(start_pos);
        }

        const std::span<const uint64_t> words = bp_bits_.words();
        std::size_t p = start_pos;

        while ((p & detail::kByteMask) != detail::kByteMask) {
            cur_excess -= detail::bit_at_word(words, p) ? 1 : -1;
            if (p == block_start) {
                return kBwdNotFound;
            }
            --p;
            if (cur_excess == target) {
                return static_cast<int64_t>(p);
            }
        }

        while ((p & detail::kWordMask) != detail::kWordMask) {
            const std::size_t byte_base = p - detail::kByteMask;
            const int64_t hit = bwd_probe_byte(detail::byte_at_word(words, byte_base), byte_base,
                                               cur_excess, target);
            if (hit != kBwdNotFound) {
                return hit;
            }
            if (byte_base == block_start) {
                return kBwdNotFound;
            }
            p = byte_base - 1U;
            if (cur_excess == target) {
                return static_cast<int64_t>(p);
            }
        }

        while (true) {
            const std::size_t word_base = p - detail::kWordMask;
            const uint64_t w = words[word_base >> detail::kWordShift];
            const int32_t ones = std::popcount(w);
            if (cur_excess - ones > target) {
                cur_excess -= (2 * ones) - static_cast<int32_t>(detail::kBitsPerWord);
            } else {
                for (int shift = 56; shift >= 0; shift -= static_cast<int>(detail::kBitsPerByte)) {
                    const int64_t hit = bwd_probe_byte(
                        static_cast<uint8_t>(w >> static_cast<unsigned>(shift)),
                        word_base + static_cast<std::size_t>(shift), cur_excess, target);
                    if (hit != kBwdNotFound) {
                        return hit;
                    }
                }
            }
            if (word_base == block_start) {
                return kBwdNotFound;
            }
            p = word_base - 1U;
            if (cur_excess == target) {
                return static_cast<int64_t>(p);
            }
        }
    }

    [[nodiscard]] int64_t bwd_search(std::size_t start_idx, int32_t cur_excess,
                                     int32_t target) const noexcept {
        if (target < 0) {
            return kBwdNotFound;
        }
        if (start_idx == 0) {
            return (target == 0) ? int64_t{-1} : kBwdNotFound;
        }

        const std::size_t leaf = start_idx >> kBlockShift;
        const std::size_t leaf_start = leaf << kBlockShift;

        if (start_idx > leaf_start) {
            const int64_t local = bwd_scan_leaf(start_idx - 1U, leaf_start, cur_excess, target);
            if (local != kBwdNotFound) {
                return local;
            }
        }

        // cur_excess is now E(leaf_start - 1)
        if (cur_excess == target) {
            return static_cast<int64_t>(leaf_start) - 1;
        }
        if (leaf == 0) {
            return kBwdNotFound;
        }

        const std::size_t num_levels = level_offsets_.size() - 1U;
        std::size_t lvl = 0;
        std::size_t idx = leaf;
        bool found = false;

        while (lvl < num_levels) {
            const std::size_t off = level_offsets_[lvl];
            const std::size_t group_start = idx & ~(kArity - 1U);
            while (idx > group_start) {
                --idx;
                if (min_excess_rmq_[off + idx] <= target) {
                    found = true;
                    break;
                }
            }
            if (found) {
                break;
            }
            idx >>= kArityShift;
            ++lvl;
        }

        if (!found) {
            return (target == 0) ? int64_t{-1} : kBwdNotFound;
        }

        while (lvl > 0) {
            --lvl;
            const std::size_t off = level_offsets_[lvl];
            const std::size_t cnt = level_offsets_[lvl + 1U] - off;
            const std::size_t c_begin = idx << kArityShift;
            std::size_t c = std::min(c_begin + kArity, cnt);
            while (c > c_begin) {
                --c;
                if (min_excess_rmq_[off + c] <= target) {
                    idx = c;
                    break;
                }
            }
        }

        const std::size_t target_start = idx << kBlockShift;
        const std::size_t target_last = target_start + kBlockBits - 1U;
        int32_t end_excess = excess_inclusive(target_last);
        const int64_t res = bwd_scan_leaf(target_last, target_start, end_excess, target);
        if (res != kBwdNotFound) {
            return res;
        }
        return (end_excess == target) ? (static_cast<int64_t>(target_start) - 1) : kBwdNotFound;
    }
};

} // namespace algoat::succinct

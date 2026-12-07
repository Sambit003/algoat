#include "r_index_test_utils.hpp"

#include <algoat/succinct/fm_index.hpp>
#include <algoat/succinct/r_index.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using algoat::succinct::FMIndex;
using algoat::succinct::RIndex;
using algoat::succinct::test_utils::generate_repetitive_dna;
using algoat::succinct::test_utils::naive_locate;

} // namespace

TEST(RIndexTest, DefaultAndEmptyText) {
    RIndex def_idx;
    EXPECT_EQ(def_idx.text_length(), 0U);
    EXPECT_EQ(def_idx.run_count(), 0U);
    EXPECT_GE(def_idx.size_in_bytes(), sizeof(RIndex));
    EXPECT_EQ(def_idx.count(""), 0U);
    EXPECT_EQ(def_idx.count("a"), 0U);
    EXPECT_TRUE(def_idx.locate("").empty());
    EXPECT_TRUE(def_idx.locate("a").empty());
    EXPECT_EQ(def_idx.extract(0, 0), "");
    EXPECT_EQ(def_idx.extract(0, 5), "");

    RIndex empty_idx{""};
    EXPECT_EQ(empty_idx.text_length(), 0U);
    EXPECT_EQ(empty_idx.run_count(), 0U);
    EXPECT_EQ(empty_idx.count("a"), 0U);
    EXPECT_TRUE(empty_idx.locate("a").empty());
    EXPECT_EQ(empty_idx.extract(0, 1), "");
}

TEST(RIndexTest, SingleCharacterText) {
    RIndex idx{"a"};
    EXPECT_EQ(idx.text_length(), 1U);
    EXPECT_EQ(idx.run_count(), 2U); // BWT("a$") = ['a', '$'] -> 2 runs
    EXPECT_GE(idx.size_in_bytes(), sizeof(RIndex));
    EXPECT_EQ(idx.count(""), 0U);
    EXPECT_EQ(idx.count("a"), 1U);
    EXPECT_EQ(idx.count("b"), 0U);
    EXPECT_EQ(idx.count("aa"), 0U);
    EXPECT_EQ(idx.locate("a"), (std::vector<std::size_t>{0}));
    EXPECT_TRUE(idx.locate("b").empty());
    EXPECT_TRUE(idx.locate("").empty());
}

TEST(RIndexTest, BananaCountAndLocate) {
    const std::string text = "banana";
    RIndex idx{text};
    EXPECT_EQ(idx.text_length(), 6U);
    EXPECT_EQ(idx.run_count(), 5U); // BWT("banana$") = [a, n, n, b, $, a, a] -> 5 runs

    for (std::string_view pat :
         {"a", "b", "n", "ana", "anana", "banana", "nan", "na", "bananas", "xyz", "c", ""}) {
        const auto expected = naive_locate(text, pat);
        EXPECT_EQ(idx.count(pat), expected.size()) << "count mismatch for pat=" << pat;
        EXPECT_EQ(idx.locate(pat), expected) << "locate mismatch for pat=" << pat;
    }

    // Null byte must not match sentinel
    constexpr std::array<char, 1> kNullPat = {'\0'};
    const std::string_view null_view(kNullPat.data(), kNullPat.size());
    EXPECT_EQ(idx.count(null_view), 0U);
    EXPECT_TRUE(idx.locate(null_view).empty());
}

TEST(RIndexTest, MississippiAndOverlappingRuns) {
    const std::string text = "mississippi_and_missouri_river";
    RIndex r_idx{text};
    FMIndex fm_idx{text};

    for (std::string_view pat :
         {"i", "s", "ss", "ssi", "issi", "ississippi", "miss", "river", "m", "z", "_"}) {
        EXPECT_EQ(r_idx.count(pat), fm_idx.count(pat)) << "pat=" << pat;
        EXPECT_EQ(r_idx.locate(pat), fm_idx.locate(pat)) << "pat=" << pat;
    }
}

TEST(RIndexTest, ArbitraryBinaryBytesIncludingNullAnd0x01And0xFF) {
    const std::vector<std::uint8_t> raw_bytes = {
        0x00, 0x01, 'h',  'e',  'l',  'l',  'o',  0x00, 0x01, 'w',  'o',  'r',
        'l',  'd',  0x00, 0xFF, 0xFE, 0xFF, 0x00, 0x01, 0xFF, 0x00, 0x00, 0xFF,
    };
    const std::string text(raw_bytes.begin(), raw_bytes.end());

    RIndex r_idx{std::span<const std::uint8_t>(raw_bytes)};
    FMIndex fm_idx{std::span<const std::uint8_t>(raw_bytes)};
    EXPECT_EQ(r_idx.text_length(), raw_bytes.size());

    // Query every single byte 0x00..0xFF
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(static_cast<std::uint8_t>(b));
        const std::string_view sv(&ch, 1);
        EXPECT_EQ(r_idx.count(sv), fm_idx.count(sv)) << "byte=" << b;
        EXPECT_EQ(r_idx.locate(sv), fm_idx.locate(sv)) << "byte=" << b;
    }

    // Multi-byte binary patterns crossing 0x00, 0x01, 0xFF
    const std::array<std::string_view, 5> patterns = {
        std::string_view("\x00\x01", 2), std::string_view("\xFF\x00", 2),
        std::string_view("\x00\x00", 2), std::string_view("o\x00\x01w", 4),
        std::string_view("hello"),
    };
    for (const std::string_view pat : patterns) {
        EXPECT_EQ(r_idx.count(pat), fm_idx.count(pat));
        EXPECT_EQ(r_idx.locate(pat), fm_idx.locate(pat));
    }

    // Extraction across binary bytes and embedded null bytes
    EXPECT_EQ(r_idx.extract(0, text.size()), text);
    EXPECT_EQ(r_idx.extract(6, 5), text.substr(6, 5));
    EXPECT_EQ(r_idx.extract(14, 10), text.substr(14, 10));
}

TEST(RIndexTest, ExtractSubstringsAndBounds) {
    const std::string text = "abracadabra";
    RIndex r_idx{text};
    FMIndex fm_idx{text};

    EXPECT_EQ(r_idx.extract(0, text.size()), text);
    EXPECT_EQ(r_idx.extract(0, 4), "abra");
    EXPECT_EQ(r_idx.extract(4, 5), "cadab");
    EXPECT_EQ(r_idx.extract(7, 4), "abra");
    EXPECT_EQ(r_idx.extract(10, 1), "a");
    EXPECT_EQ(r_idx.extract(3, 0), "");

    // Clamping and out-of-range positions match FMIndex
    EXPECT_EQ(r_idx.extract(7, 100), fm_idx.extract(7, 100));
    EXPECT_EQ(r_idx.extract(0, std::numeric_limits<std::size_t>::max()), text);
    EXPECT_EQ(r_idx.extract(text.size(), 5), "");
    EXPECT_EQ(r_idx.extract(text.size() + 10U, 5), "");
}

TEST(RIndexTest, DegeneratePeriodicStrings) {
    // 1. Monochromatic string: r = 2, N / r = 50,000
    const std::string mono(100'000U, 'a');
    RIndex mono_idx{mono};
    EXPECT_EQ(mono_idx.text_length(), mono.size());
    EXPECT_EQ(mono_idx.run_count(), 2U);
    EXPECT_EQ(mono_idx.count("a"), mono.size());
    EXPECT_EQ(mono_idx.count("aaaaa"), mono.size() - 4U);
    EXPECT_EQ(mono_idx.extract(0, 16), std::string(16, 'a'));
    EXPECT_EQ(mono_idx.extract(50'000U, 64), std::string(64, 'a'));
    EXPECT_EQ(mono_idx.extract(99'990U, 20), std::string(10, 'a'));

    // 2. Period-2 alternating string: r = 3, N / r = 33,333
    std::string alt;
    alt.reserve(100'000U);
    for (std::size_t i = 0; i < 50'000U; ++i) {
        alt.append("ab");
    }
    RIndex alt_idx{alt};
    EXPECT_EQ(alt_idx.run_count(), 3U);
    EXPECT_EQ(alt_idx.count("ab"), 50'000U);
    EXPECT_EQ(alt_idx.count("ba"), 49'999U);
    EXPECT_EQ(alt_idx.count("aa"), 0U);
    EXPECT_EQ(alt_idx.extract(0, 17), alt.substr(0, 17));
    EXPECT_EQ(alt_idx.extract(33'333U, 25), alt.substr(33'333U, 25));
    EXPECT_EQ(alt_idx.extract(99'980U, 20), alt.substr(99'980U, 20));

    // 3. Period-4 DNA repeat
    std::string dna_rep;
    dna_rep.reserve(100'000U);
    for (std::size_t i = 0; i < 25'000U; ++i) {
        dna_rep.append("ACGT");
    }
    RIndex rep_idx{dna_rep};
    EXPECT_LE(rep_idx.run_count(), 6U);
    EXPECT_EQ(rep_idx.count("ACGT"), 25'000U);
    EXPECT_EQ(rep_idx.extract(12'345U, 31), dna_rep.substr(12'345U, 31));
    EXPECT_EQ(rep_idx.extract(77'777U, 100), dna_rep.substr(77'777U, 100));
}

TEST(RIndexTest, ExhaustiveSmallAndBoundaryStrings) {
    const std::vector<std::string> texts = {
        "a",
        "aa",
        "ab",
        "ba",
        "aaa",
        "aab",
        "aba",
        "abb",
        "baa",
        "bab",
        "bba",
        "aaaa",
        "abab",
        "abba",
        "aabb",
        std::string("\x00", 1),
        std::string("\x00\x00", 2),
        std::string("\x00\xFF", 2),
        std::string("\xFF\x00", 2),
        std::string("\xFF\xFF", 2),
        std::string("\x00\x01\x00\x01\xFF", 5),
    };

    for (const std::string& text : texts) {
        RIndex r_idx{text};
        FMIndex fm_idx{text};
        ASSERT_EQ(r_idx.text_length(), fm_idx.text_length());
        ASSERT_GE(r_idx.run_count(), 2U);
        ASSERT_LE(r_idx.run_count(), text.size() + 1U);

        for (std::size_t i = 0; i < text.size(); ++i) {
            for (std::size_t len = 1U; i + len <= text.size(); ++len) {
                const std::string_view sub(text.data() + i, len);
                EXPECT_EQ(r_idx.count(sub), fm_idx.count(sub));
                EXPECT_EQ(r_idx.locate(sub), fm_idx.locate(sub));
                EXPECT_EQ(r_idx.extract(i, len), fm_idx.extract(i, len));
            }
        }
        EXPECT_EQ(r_idx.extract(0, text.size()), text);
    }
}

TEST(RIndexTest, CopyAndMoveSemantics) {
    const std::string text = "abracadabra_abracadabra_banana";
    RIndex orig{text};

    RIndex copied{orig};
    EXPECT_EQ(copied.text_length(), orig.text_length());
    EXPECT_EQ(copied.run_count(), orig.run_count());
    EXPECT_EQ(copied.size_in_bytes(), orig.size_in_bytes());
    EXPECT_EQ(copied.locate("abra"), orig.locate("abra"));
    EXPECT_EQ(copied.extract(0, text.size()), text);

    RIndex copy_assigned;
    copy_assigned = orig;
    EXPECT_EQ(copy_assigned.locate("ana"), orig.locate("ana"));
    EXPECT_EQ(copy_assigned.extract(5, 10), text.substr(5, 10));

    RIndex moved{std::move(copied)};
    EXPECT_EQ(moved.text_length(), orig.text_length());
    EXPECT_EQ(moved.locate("abra"), orig.locate("abra"));
    EXPECT_EQ(moved.extract(0, text.size()), text);

    RIndex move_assigned;
    move_assigned = std::move(copy_assigned);
    EXPECT_EQ(move_assigned.locate("ana"), orig.locate("ana"));
    EXPECT_EQ(move_assigned.extract(5, 10), text.substr(5, 10));
}

TEST(RIndexTest, RepetitiveCorpusEquivalence50MutatedCopies100KB) {
    // Acceptance criterion: 100% equivalence of count, locate, and extract with FMIndex
    // across 50 mutated copies of a 100 KB text (5 MB total)
    constexpr std::size_t kBaseLen = 100'000U;
    constexpr std::size_t kCopies = 50U;
    constexpr std::size_t kMutationsPerCopy = 50U; // 0.05% point mutation rate

    const std::string corpus =
        generate_repetitive_dna(kBaseLen, kCopies, kMutationsPerCopy, 20260182ULL);

    const RIndex r_idx{corpus};
    const FMIndex fm_idx{corpus};

    ASSERT_EQ(r_idx.text_length(), kBaseLen * kCopies);
    ASSERT_EQ(r_idx.text_length(), fm_idx.text_length());

    // BWT collapses dramatically on repetitive pangenome-like corpora
    EXPECT_LT(r_idx.run_count(), 200'000U);
    // Space must be dramatically smaller than standard FMIndex and raw 5 MB text
    EXPECT_LT(r_idx.size_in_bytes(), fm_idx.memory_usage_bytes() / 4U);
    EXPECT_LT(r_idx.size_in_bytes(), corpus.size() / 2U);

    // 100% exact equivalence on 200 random queries (count + locate)
    std::mt19937_64 rng(20260183ULL);
    for (std::size_t q = 0; q < 200U; ++q) {
        const std::size_t len = 6U + (rng() % 20U);
        const std::size_t pos = rng() % (corpus.size() - len);
        const std::string_view pat(corpus.data() + pos, len);

        const std::size_t r_cnt = r_idx.count(pat);
        const std::size_t fm_cnt = fm_idx.count(pat);
        ASSERT_EQ(r_cnt, fm_cnt) << "count mismatch at query " << q;

        const std::vector<std::size_t> r_locs = r_idx.locate(pat);
        const std::vector<std::size_t> fm_locs = fm_idx.locate(pat);
        ASSERT_EQ(r_locs.size(), r_cnt);
        ASSERT_EQ(r_locs, fm_locs) << "locate mismatch at query " << q;
    }

    // Absent pattern equivalence
    for (std::string_view absent : {"NNNNNN", "ACGTZ", "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"}) {
        EXPECT_EQ(r_idx.count(absent), fm_idx.count(absent));
        EXPECT_EQ(r_idx.locate(absent), fm_idx.locate(absent));
    }

    // 100% exact equivalence on 100 random extract queries (including copy boundaries)
    for (std::size_t q = 0; q < 100U; ++q) {
        const std::size_t len = 1U + (rng() % 256U);
        const std::size_t pos = (q < 10U) ? ((q + 1U) * kBaseLen - 32U) : (rng() % corpus.size());
        const std::string r_ext = r_idx.extract(pos, len);
        const std::string fm_ext = fm_idx.extract(pos, len);
        ASSERT_EQ(r_ext, fm_ext) << "extract mismatch at pos=" << pos << " len=" << len;
    }
}

TEST(RIndexTest, SpaceScalesStrictlyWithRunsNotTextLength) {
    // 16x increase in raw text length N (200 KB -> 800 KB -> 3.2 MB) with near-constant BWT runs r
    constexpr std::size_t kBaseLen = 20'000U;
    const std::string t10 = generate_repetitive_dna(kBaseLen, 10U, 0U, 99887766ULL);
    const std::string t40 = generate_repetitive_dna(kBaseLen, 40U, 0U, 99887766ULL);
    const std::string t160 = generate_repetitive_dna(kBaseLen, 160U, 0U, 99887766ULL);

    const RIndex r10{t10};
    const RIndex r40{t40};
    const RIndex r160{t160};

    const FMIndex fm10{t10};
    const FMIndex fm160{t160};

    // BWT run count stays practically constant despite 16x longer text
    EXPECT_LE(r160.run_count(), r10.run_count() + 100U);
    EXPECT_LE(r40.run_count(), r10.run_count() + 100U);

    // RIndex memory grows by < 1.5x (logarithmic in N/r), while FMIndex grows linearly (> 10x)
    EXPECT_LT(r160.size_in_bytes(), (r10.size_in_bytes() * 3U) / 2U);
    EXPECT_GT(fm160.memory_usage_bytes(), fm10.memory_usage_bytes() * 10U);

    // At 160 copies (3.2 MB), RIndex is > 10x smaller than FMIndex
    EXPECT_LT(r160.size_in_bytes() * 10U, fm160.memory_usage_bytes());

    // Sanity check query fidelity on the 160-copy index
    const std::string_view probe(t160.data() + 1234U, 24U);
    EXPECT_EQ(r160.count(probe), fm160.count(probe));
    EXPECT_EQ(r160.locate(probe), fm160.locate(probe));
    EXPECT_EQ(r160.extract(159U * kBaseLen + 500U, 64U), t160.substr(159U * kBaseLen + 500U, 64U));
}

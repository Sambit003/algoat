/**
 * @file test_import.cpp
 * @brief Integration tests for C++20 primary module interface (import algoat;).
 *
 * Validates that importing the module exposes the complete public API including
 * free-function sorting and searching, sub-namespaces, policy tags, runtime
 * dispatcher/config, and constexpr execution without any header inclusions of algoat.
 */

#include <algorithm>
#include <array>
#include <concepts>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

import algoat;

// Compile-time verification that algoat::sort and algoat::search work in constexpr contexts
constexpr bool verify_constexpr_module_sort() {
    std::array<int, 6> arr{42, 7, 19, -3, 0, 99};
    algoat::sort(arr);
    return arr[0] == -3 && arr[1] == 0 && arr[2] == 7 && arr[3] == 19 && arr[4] == 42 &&
           arr[5] == 99;
}
static_assert(verify_constexpr_module_sort(),
              "algoat::sort must work in constexpr via module import");

constexpr bool verify_constexpr_module_search() {
    std::array<int, 5> sorted_arr{10, 20, 30, 40, 50};
    auto idx = algoat::search(sorted_arr, 30);
    return idx.has_value() && *idx == 2;
}
static_assert(verify_constexpr_module_search(),
              "algoat::search must work in constexpr via module import");

TEST(ModuleImportTest, VectorRangeSort) {
    std::vector<int> data{5, 2, 8, 1, 9, 3, 7, 4, 6};
    algoat::sort(data);
    EXPECT_TRUE(std::is_sorted(data.begin(), data.end()));
    EXPECT_EQ(data.front(), 1);
    EXPECT_EQ(data.back(), 9);
}

TEST(ModuleImportTest, SpanSortWithCustomComparator) {
    std::vector<int> data{1, 5, 2, 4, 3};
    algoat::sort(std::span<int>(data), std::greater<int>{});
    EXPECT_TRUE(std::is_sorted(data.begin(), data.end(), std::greater<int>{}));
    EXPECT_EQ(data.front(), 5);
    EXPECT_EQ(data.back(), 1);
}

TEST(ModuleImportTest, SortWithProjection) {
    struct Item {
        int id;
        std::string name;
    };
    std::vector<Item> items{{3, "c"}, {1, "a"}, {2, "b"}};
    algoat::sort(items, {}, &Item::id);
    EXPECT_EQ(items[0].id, 1);
    EXPECT_EQ(items[1].id, 2);
    EXPECT_EQ(items[2].id, 3);
}

TEST(ModuleImportTest, VectorRangeSearch) {
    std::vector<int> sorted_data{2, 4, 6, 8, 10, 12, 14};
    auto found = algoat::search(sorted_data, 8);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, 3);

    auto missing = algoat::search(sorted_data, 7);
    EXPECT_FALSE(missing.has_value());
}

TEST(ModuleImportTest, SpanSearch) {
    std::vector<int> sorted_data{100, 200, 300, 400};
    std::span<const int> s(sorted_data);
    auto found = algoat::search(s, 300);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, 2);
}

TEST(ModuleImportTest, SortingSubnamespaceFunctions) {
    std::vector<int> qdata{9, 1, 8, 2, 7, 3};
    algoat::sorting::quicksort(qdata);
    EXPECT_TRUE(std::is_sorted(qdata.begin(), qdata.end()));

    std::vector<int> idata{4, 2, 5, 1, 3};
    algoat::sorting::introsort(idata);
    EXPECT_TRUE(std::is_sorted(idata.begin(), idata.end()));

    std::vector<int> tdata{6, 5, 4, 3, 2, 1};
    algoat::sorting::timsort(tdata);
    EXPECT_TRUE(std::is_sorted(tdata.begin(), tdata.end()));

    std::vector<int> pdata{10, 3, 7, 2, 8, 1, 9};
    algoat::sorting::pdqsort(pdata);
    EXPECT_TRUE(std::is_sorted(pdata.begin(), pdata.end()));

    std::vector<int> padapter_data{5, 4, 3, 2, 1};
    algoat::sorting::PdqSort{}.sort(std::span{padapter_data});
    EXPECT_TRUE(std::is_sorted(padapter_data.begin(), padapter_data.end()));

    std::vector<int> skadata{12, 3, 8, 1, 15, 2, 9, 4};
    algoat::sorting::ska_sort(skadata);
    EXPECT_TRUE(std::is_sorted(skadata.begin(), skadata.end()));

    std::vector<int> ska_adapter_data{9, 8, 7, 6, 5, 4};
    algoat::sorting::SkaSort{}.sort(std::span{ska_adapter_data});
    EXPECT_TRUE(std::is_sorted(ska_adapter_data.begin(), ska_adapter_data.end()));

    std::vector<int> graildata{14, 2, 9, 1, 18, 5, 11, 3};
    algoat::sorting::grailsort(graildata);
    EXPECT_TRUE(std::is_sorted(graildata.begin(), graildata.end()));

    std::vector<int> grail_adapter_data{8, 7, 6, 5, 4, 3, 2, 1};
    algoat::sorting::GrailSort{}.sort(std::span{grail_adapter_data});
    EXPECT_TRUE(std::is_sorted(grail_adapter_data.begin(), grail_adapter_data.end()));
}

TEST(ModuleImportTest, SearchingSubnamespaceFunctions) {
    std::vector<int> data{10, 20, 30, 40, 50};
    auto b_res = algoat::searching::binary_search(data, 40);
    ASSERT_TRUE(b_res.has_value());
    EXPECT_EQ(*b_res, 3);

    auto l_res = algoat::searching::linear_search(data, 20);
    ASSERT_TRUE(l_res.has_value());
    EXPECT_EQ(*l_res, 1);

    auto bl_it = algoat::searching::branchless_lower_bound(data.begin(), data.end(), 35);
    EXPECT_EQ(bl_it, data.begin() + 3);
    EXPECT_EQ(*bl_it, 40);

    auto gs_it = algoat::searching::galloping_search(data.begin(), data.end(), 20);
    EXPECT_EQ(gs_it, data.begin() + 1);
    EXPECT_EQ(*gs_it, 20);

    algoat::searching::BranchlessBinarySearch bbs;
    EXPECT_EQ(bbs.name(), "branchlessbinarysearch");
    EXPECT_TRUE(bbs.search(std::span<const int>{data}, 30).has_value());

    algoat::searching::GallopingSearch gs;
    EXPECT_EQ(gs.name(), "gallopingsearch");
    EXPECT_TRUE(gs.search(std::span<const int>{data}, 10).has_value());

    auto hint_res = algoat::search(data, 20, algoat::core::SearchHint::NearStart);
    ASSERT_TRUE(hint_res.has_value());
    EXPECT_EQ(*hint_res, 1);
}

TEST(ModuleImportTest, PolicyChainingAndDescriptor) {
    using namespace algoat::meta::policy;
    constexpr auto chain = stable | in_place;
    constexpr auto desc = chain.to_descriptor();
    static_assert(desc.stable, "Descriptor must have stable flag set");
    static_assert(desc.in_place, "Descriptor must have in_place flag set");
    static_assert(!desc.nearly_sorted, "Descriptor nearly_sorted must be false");
    EXPECT_TRUE(desc.stable);
    EXPECT_TRUE(desc.in_place);
}

TEST(ModuleImportTest, GlobalConfigAndDispatcher) {
    auto config = algoat::get_global_config();
    ASSERT_NE(config, nullptr);
    EXPECT_GT(config->sorting.small_threshold.value_or(32), 0);

    auto dispatcher = algoat::get_dispatcher();
    std::vector<int> data{3, 1, 2};
    dispatcher.sort(std::span<int>(data));
    EXPECT_TRUE(std::is_sorted(data.begin(), data.end()));
}

TEST(ModuleImportTest, UtilityClampAndConcepts) {
    constexpr int clamped = algoat::clamp(15, 0, 10);
    static_assert(clamped == 10, "algoat::clamp must be usable in constexpr via module import");
    EXPECT_EQ(clamped, 10);
    EXPECT_EQ(algoat::clamp(-5, 0, 10), 0);
    EXPECT_EQ(algoat::clamp(5, 0, 10), 5);

    static_assert(algoat::concepts::Size16Bit<uint16_t>,
                  "algoat::concepts::Size16Bit must be exported");
    static_assert(algoat::concepts::Float16OrInt16<uint16_t>,
                  "algoat::concepts::Float16OrInt16 must be exported");
}

TEST(ModuleImportTest, BooleanAndFloat16Sorts) {
    std::array<bool, 5> bool_data{true, false, true, false, true};
    algoat::sorting::boolean_sort(std::span<bool>(bool_data));
    EXPECT_FALSE(bool_data[0]);
    EXPECT_FALSE(bool_data[1]);
    EXPECT_TRUE(bool_data[2]);
    EXPECT_TRUE(bool_data[3]);
    EXPECT_TRUE(bool_data[4]);

    std::vector<uint16_t> f16_data{0x3C00, 0x8000, 0x0000, 0xBC00};
    algoat::numerics::sort_float16(std::span<uint16_t>(f16_data));
    std::vector<uint16_t> expected{0xBC00, 0x8000, 0x0000, 0x3C00};
    EXPECT_EQ(f16_data, expected);
}

TEST(ModuleImportTest, StringsSuiteBurstsortAndMultikeyQuicksort) {
    std::vector<std::string> words1 = {"cherry", "banana", "apple", "date"};
    algoat::strings::burstsort(std::span<std::string>{words1});
    EXPECT_TRUE(std::is_sorted(words1.begin(), words1.end()));

    std::vector<std::string_view> words2 = {"grape", "elderberry", "fig", "apricot"};
    algoat::strings::multikey_quicksort(std::span<std::string_view>{words2});
    EXPECT_TRUE(std::is_sorted(words2.begin(), words2.end()));
}

TEST(ModuleImportTest, StringsSuiteSubstringSearch) {
    std::string text = "the quick brown fox jumps over the lazy dog";
    EXPECT_EQ(algoat::find_substring(text, "quick"), 4);
    EXPECT_EQ(algoat::strings::find_substring(text, "fox"), 16);

    auto all_the = algoat::strings::find_all_substrings(text, "the");
    std::vector<std::string_view::size_type> expected_the = {0, 31};
    EXPECT_EQ(all_the, expected_the);

    auto it = algoat::search_pattern(text, "lazy");
    ASSERT_NE(it, text.end());
    EXPECT_EQ(std::distance(text.begin(), it), 35);
}

TEST(ModuleImportTest, SuccinctSuiteRoaringBitmap) {
    algoat::succinct::RoaringBitmap rb;
    rb.add(42);
    rb.add(100000);
    EXPECT_EQ(rb.cardinality(), 2);
    EXPECT_TRUE(rb.contains(42));
    EXPECT_TRUE(rb.contains(100000));
    EXPECT_FALSE(rb.contains(99));

    algoat::RoaringBitmap rb_alias;
    rb_alias.add(7);
    EXPECT_TRUE(rb_alias.contains(7));
}

TEST(ModuleImportTest, SuccinctSuiteRankSelectBitVector) {
    std::vector<bool> bits = {true, false, true, true, false, true};
    algoat::succinct::RankSelectBitVector bv(bits);
    EXPECT_EQ(bv.num_bits(), 6ULL);
    EXPECT_EQ(bv.total_ones(), 4ULL);
    EXPECT_EQ(bv.rank1(3), 2ULL);
    EXPECT_EQ(bv.select1(1), 0ULL);
    EXPECT_EQ(bv.select1(2), 2ULL);

    algoat::RankSelectBitVector bv_alias(bits);
    EXPECT_EQ(bv_alias.rank1(3), 2ULL);
}

TEST(ModuleImportTest, StaticSearchAndSelectPolicyDispatch) {
    namespace p = algoat::meta::policy;

    std::vector<int> sorted = {2, 5, 8, 12, 16, 23, 38, 56};
    EXPECT_EQ(algoat::meta::static_search(sorted, 16, p::branchless | p::prefetch), 4);
    EXPECT_EQ(algoat::meta::static_search(sorted, 23, p::eytzinger | p::prefetch), 5);
    EXPECT_EQ(algoat::meta::static_search(sorted, 38, p::static_btree), 6);
    EXPECT_EQ(algoat::meta::static_search(sorted, 8, p::galloping), 2);
    EXPECT_EQ(algoat::meta::static_search(sorted, 99, p::branchless), std::nullopt);

    std::vector<int> data = {42, 7, 19, 3, 25, 11, 17};
    auto it1 = algoat::meta::static_select(data, 3, p::introselect | p::in_place);
    EXPECT_EQ(*it1, 17);

    std::vector<int> data2 = {42, 7, 19, 3, 25, 11, 17};
    auto it2 = algoat::meta::static_select(data2, 4, p::floyd_rivest);
    EXPECT_EQ(*it2, 19);

    std::vector<int> data3 = {42, 7, 19, 3, 25, 11, 17};
    auto it3 = algoat::meta::static_select(data3, 1, p::branchless);
    EXPECT_EQ(*it3, 7);
}

TEST(ModuleImportTest, SimdSortingNetworkExport) {
    std::array<std::int32_t, 8> data8 = {8, 3, 7, 1, 5, 2, 6, 4};
    algoat::meta::SIMDSortingNetwork<8, std::int32_t>::sort(std::span<std::int32_t, 8>{data8});
    EXPECT_TRUE(std::is_sorted(data8.begin(), data8.end()));

    std::array<double, 16> data16 = {16.0, 2.0, 14.0, 4.0, 12.0, 6.0, 10.0, 8.0,
                                     15.0, 1.0, 13.0, 3.0, 11.0, 5.0, 9.0,  7.0};
    algoat::meta::sort_simd_network(std::span<double, 16>{data16});
    EXPECT_TRUE(std::is_sorted(data16.begin(), data16.end()));
}

TEST(ModuleImportTest, HardwareTopologyExport) {
    const auto& topo = algoat::core::HardwareTopology::instance();
    EXPECT_GT(topo.l1d_cache_size(), 0U);
    EXPECT_GT(topo.cache_line_size(), 0U);
    EXPECT_GT(topo.optimal_l1_block_elements<int>(0.5), 0U);

    const algoat::core::CacheProperties& props = topo.l1d_properties();
    EXPECT_EQ(props.level, 1U);
    EXPECT_EQ(props.size_bytes, topo.l1d_cache_size());
}

TEST(ModuleImportTest, StackArenaAndScratchBufferPmrExport) {
    algoat::core::StackArena<4096> arena;
    EXPECT_EQ(arena.capacity(), 4096U);

    algoat::core::ScratchBuffer<int> scratch(8, arena.resource());
    EXPECT_EQ(scratch.size(), 8U);

    std::vector<int> merge_vec = {9, 3, 7, 1, 5, 2, 8, 4, 6};
    algoat::sorting::mergesort(std::span{merge_vec}, arena.resource());
    EXPECT_TRUE(std::is_sorted(merge_vec.begin(), merge_vec.end()));

    std::vector<int> lsd_vec = {90, -10, 40, 20, -30, 0};
    algoat::sorting::radixsort_lsd(std::span{lsd_vec}, arena.resource());
    EXPECT_TRUE(std::is_sorted(lsd_vec.begin(), lsd_vec.end()));

    std::vector<int> msd_vec = {90, -10, 40, 20, -30, 0};
    algoat::sorting::radixsort_msd(std::span{msd_vec}, arena.resource());
    EXPECT_TRUE(std::is_sorted(msd_vec.begin(), msd_vec.end()));

    arena.release();
    std::vector<int> radix_vec = {90, -10, 40, 20, -30, 0};
    algoat::sorting::radixsort(std::span{radix_vec}, arena.resource());
    EXPECT_TRUE(std::is_sorted(radix_vec.begin(), radix_vec.end()));
}

TEST(ModuleImportTest, GeometryPolygonBooleanExport) {
    algoat::geometry::BooleanPolygon<> a;
    a.outer_ring = {{0.0, 0.0}, {10.0, 0.0}, {10.0, 10.0}, {0.0, 10.0}};

    algoat::geometry::boolean::Polygon<> b;
    b.outer_ring = {{5.0, 5.0}, {15.0, 5.0}, {15.0, 15.0}, {5.0, 15.0}};

    algoat::MultiPolygon<> inter = algoat::polygon_intersection(a, b);
    ASSERT_EQ(inter.size(), 1u);
    EXPECT_NEAR(inter[0].area(), 25.0, 1e-12);

    auto uni = algoat::geometry::polygon_boolean(a, b, algoat::BooleanOp::Union);
    ASSERT_EQ(uni.size(), 1u);
    EXPECT_NEAR(uni[0].area(), 175.0, 1e-12);

    auto uni_helper = algoat::polygon_union(a, b);
    ASSERT_EQ(uni_helper.size(), 1u);
    EXPECT_NEAR(uni_helper[0].area(), 175.0, 1e-12);

    auto diff = algoat::polygon_difference(a, b);
    ASSERT_EQ(diff.size(), 1u);
    EXPECT_NEAR(diff[0].area(), 75.0, 1e-12);

    auto sym = algoat::polygon_xor(a, b);
    ASSERT_EQ(sym.size(), 2u);
    EXPECT_NEAR(sym[0].area() + sym[1].area(), 150.0, 1e-12);
}

TEST(ModuleImportTest, GeometryRStarTreeExport) {
    algoat::BoundingBox<double, 2> b1{{0.0, 0.0}, {4.0, 4.0}};
    algoat::geometry::BoundingBox<double, 2> b2{{3.0, 3.0}, {7.0, 7.0}};
    EXPECT_TRUE(b1.intersects(b2));
    EXPECT_DOUBLE_EQ(b1.area(), 16.0);

    algoat::RStarTree<int> tree;
    std::vector<std::pair<algoat::BoundingBox<double, 2>, int>> items = {{b1, 1}, {b2, 2}};
    tree.bulk_load(items);
    tree.insert(algoat::BoundingBox<double, 2>{{10.0, 10.0}, {12.0, 12.0}}, 3);
    EXPECT_EQ(tree.size(), 3u);

    auto hits = tree.search_intersecting(algoat::BoundingBox<double, 2>{{2.5, 2.5}, {3.5, 3.5}});
    std::sort(hits.begin(), hits.end());
    EXPECT_EQ(hits, (std::vector<int>{1, 2}));

    auto knn = tree.knn_search({1.0, 1.0}, 1);
    ASSERT_EQ(knn.size(), 1u);
    EXPECT_EQ(knn[0].first, 1);

    EXPECT_TRUE(tree.remove(b1, 1));
    EXPECT_EQ(tree.size(), 2u);
}

TEST(ModuleImportTest, GeometryBentleyOttmannExport) {
    std::vector<algoat::LineSegment<double>> segs = {
        {{0.0, 0.0}, {10.0, 10.0}},
        {{0.0, 10.0}, {10.0, 0.0}},
        {{5.0, 0.0}, {5.0, 10.0}},
    };
    const auto hits = algoat::geometry::bentley_ottmann(segs);
    ASSERT_EQ(hits.size(), 3u);
    EXPECT_EQ(algoat::count_intersections(segs), 3u);
    EXPECT_DOUBLE_EQ(hits[0].point[0], 5.0);
    EXPECT_DOUBLE_EQ(hits[0].point[1], 5.0);
}

TEST(ModuleImportTest, GeometrySmallestEnclosingBallExport) {
    std::vector<std::array<double, 2>> pts2 = {{0.0, 0.0}, {6.0, 0.0}, {0.0, 8.0}};
    const algoat::BoundingSphere<double, 2> circle = algoat::smallest_enclosing_circle(pts2);
    EXPECT_NEAR(circle.center[0], 3.0, 1e-12);
    EXPECT_NEAR(circle.center[1], 4.0, 1e-12);
    EXPECT_NEAR(circle.radius, 5.0, 1e-12);
    EXPECT_TRUE(circle.contains({0.0, 0.0}));
    EXPECT_NEAR(circle.volume(), std::numbers::pi * 25.0, 1e-12);

    std::vector<std::array<double, 3>> pts3 = {
        {1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const algoat::geometry::BoundingSphere<double, 3> sphere =
        algoat::geometry::smallest_enclosing_ball(std::span<const std::array<double, 3>>{pts3});
    EXPECT_NEAR(sphere.center[0], 0.0, 1e-12);
    EXPECT_NEAR(sphere.center[1], 0.0, 1e-12);
    EXPECT_NEAR(sphere.center[2], 0.0, 1e-12);
    EXPECT_NEAR(sphere.radius, 1.0, 1e-12);
    EXPECT_TRUE(sphere.contains({0.0, 0.0, 1.0}));
    EXPECT_NEAR(sphere.volume(), (4.0 / 3.0) * std::numbers::pi, 1e-12);

    const auto ball_top = algoat::smallest_enclosing_ball(pts3);
    EXPECT_NEAR(ball_top.radius, 1.0, 1e-12);
}

TEST(ModuleImportTest, GraphDAryHeapExport) {
    algoat::graph::DAryHeap<4, double, uint32_t> heap;
    heap.push(0u, 3.5);
    heap.push(1u, 1.25);
    EXPECT_EQ(heap.top_index(), 1u);
}

TEST(ModuleImportTest, GraphNetworkSimplexExport) {
    algoat::NetworkSimplex<> ns(3);
    ns.set_supply(0, 5);
    ns.set_supply(2, -5);
    ns.add_edge(0, 1, 10, 2, /*lower_bound=*/2);
    ns.add_edge(1, 2, 10, 3);
    ns.add_edge(0, 2, 10, -1);

    ASSERT_EQ(ns.run(), algoat::NetworkSimplex<>::ProblemType::Optimal);
    // 2 forced via 0->1->2 (cost 10), 3 via 0->2 (cost -3) -> total 7
    EXPECT_EQ(ns.total_cost(), 7);
    EXPECT_EQ(ns.flow(0), 2);
    EXPECT_EQ(ns.flow(1), 2);
    EXPECT_EQ(ns.flow(2), 3);

    using NS64 = algoat::graph::NetworkSimplex<int64_t, int64_t>;
    NS64 inf_ns(2);
    inf_ns.set_supply(0, 4);
    inf_ns.set_supply(1, -4);
    inf_ns.add_edge(0, 1, 2, 1);
    EXPECT_EQ(inf_ns.run(), NS64::ProblemType::Infeasible);

    NS64 unb_ns(2);
    constexpr auto kInf = NS64::kInfiniteCapacity;
    unb_ns.add_edge(0, 1, kInf, -3);
    unb_ns.add_edge(1, 0, kInf, 1);
    EXPECT_EQ(unb_ns.run(), NS64::ProblemType::Unbounded);
}

TEST(ModuleImportTest, GraphLinkCutTreeExport) {
    algoat::LinkCutTree<> lct(4);
    lct.update_vertex(0, 10);
    lct.update_vertex(1, -4);
    lct.update_vertex(2, 7);
    lct.update_vertex(3, 2);

    lct.link(1, 0);
    lct.link(2, 1);
    lct.link(3, 0);

    EXPECT_TRUE(lct.connected(2, 3));
    EXPECT_EQ(lct.find_root(2), 0U);
    EXPECT_EQ(lct.query_path_sum(2, 3), 15);
    EXPECT_EQ(lct.query_path_min(2, 3), -4);

    lct.make_root(2);
    EXPECT_EQ(lct.find_root(3), 2U);
    lct.cut(1, 2);
    EXPECT_FALSE(lct.connected(2, 3));

    algoat::graph::LinkCutTree<double> lct_d(2);
    lct_d.update_vertex(0, 1.5);
    lct_d.update_vertex(1, 2.25);
    lct_d.link(1, 0);
    EXPECT_DOUBLE_EQ(lct_d.query_path_sum(0, 1), 3.75);
    EXPECT_DOUBLE_EQ(lct_d.query_path_min(0, 1), 1.5);
}

TEST(ModuleImportTest, GraphBiconnectivityExport) {
    using ResT = algoat::BiconnectivityResult;
    using BbtT = algoat::BridgeBlockTree;
    using BctT = algoat::BlockCutTree;
    using CsrVoidT = algoat::CSRGraph<void>;
    using CsrDoubleT = algoat::graph::CSRGraph<double>;
    static_assert(
        std::is_same_v<decltype(&algoat::find_biconnectivity<void>), ResT (*)(const CsrVoidT&)>);
    static_assert(std::is_same_v<decltype(&algoat::build_bridge_block_tree<void>),
                                 BbtT (*)(const CsrVoidT&)>);
    static_assert(std::is_same_v<decltype(&algoat::graph::build_block_cut_tree<void>),
                                 BctT (*)(const CsrVoidT&)>);
    static_assert(std::is_same_v<decltype(&algoat::graph::find_biconnectivity<double>),
                                 ResT (*)(const CsrDoubleT&)>);

    // MSVC 2022 hangs at runtime when executing CSRGraph<void>::build_from_edges across an .ifc
    // module boundary; runtime behavior on MSVC is covered by BiconnectivityTest and
    // BiconnectivityPBT in header mode.
#if !defined(_MSC_VER)
    const std::vector<std::pair<algoat::VertexId, algoat::VertexId>> edges = {
        {0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}, {5, 3}};
    const auto g = algoat::CSRGraph<void>::build_from_edges(6, edges, false);

    const algoat::BiconnectivityResult res = algoat::find_biconnectivity(g);
    EXPECT_EQ(res.articulation_points, (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(res.bridges, (std::vector<std::pair<std::size_t, std::size_t>>{{2, 3}}));
    EXPECT_EQ(res.biconnected_components.size(), 3U);

    const algoat::BridgeBlockTree bbt = algoat::build_bridge_block_tree(g);
    EXPECT_EQ(bbt.condensed_tree.num_vertices(), 2U);
    EXPECT_EQ(bbt.condensed_tree.num_edges(), 2U);

    const algoat::BlockCutTree bct = algoat::graph::build_block_cut_tree(g);
    EXPECT_EQ(bct.num_articulation_nodes, 2U);
    EXPECT_EQ(bct.num_block_nodes, 3U);

    const std::vector<std::tuple<algoat::graph::VertexId, algoat::graph::VertexId, double>>
        w_edges = {{0, 1, 1.0}, {1, 2, 2.0}};
    const auto wg = algoat::graph::CSRGraph<double>::build_from_weighted_edges(3, w_edges, false);
    const algoat::graph::BiconnectivityResult wres = algoat::graph::find_biconnectivity(wg);
    EXPECT_EQ(wres.articulation_points, (std::vector<std::size_t>{1}));
    EXPECT_EQ(wres.bridges.size(), 2U);
#endif
}

TEST(ModuleImportTest, GraphGlobalMinCutExport) {
    using ResI64 = algoat::GlobalMinCutResult<int64_t>;
    using ResF64 = algoat::graph::GlobalMinCutResult<double>;
    using CsrVoidT = algoat::CSRGraph<void>;
    using CsrDoubleT = algoat::graph::CSRGraph<double>;
    static_assert(std::is_same_v<decltype(&algoat::global_min_cut<int64_t, void>),
                                 ResI64 (*)(const CsrVoidT&, std::span<const int64_t>)>);
    static_assert(std::is_same_v<decltype(&algoat::graph::global_min_cut<double, double>),
                                 ResF64 (*)(const CsrDoubleT&, std::span<const double>)>);

#if !defined(_MSC_VER)
    const std::vector<std::pair<algoat::VertexId, algoat::VertexId>> edges = {
        {0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}, {5, 3}};
    const auto g = algoat::CSRGraph<void>::build_from_edges(6, edges, false);
    std::vector<int64_t> weights(g.num_edges(), 10);
    if (auto e23 = g.find_out_edge_index(2, 3)) {
        weights[*e23] = 2;
    }
    if (auto e32 = g.find_out_edge_index(3, 2)) {
        weights[*e32] = 2;
    }

    const algoat::GlobalMinCutResult<int64_t> res =
        algoat::global_min_cut<int64_t>(g, std::span<const int64_t>{weights});
    EXPECT_EQ(res.min_cut_weight, 2);
    EXPECT_EQ(res.partition_s.size() + res.partition_t.size(), 6U);
    EXPECT_FALSE(res.partition_s.empty());
    EXPECT_FALSE(res.partition_t.empty());
#endif
}

TEST(ModuleImportTest, GraphCommunityExport) {
    using ResT = algoat::CommunityResult;
    using MethodT = algoat::CommunityMethod;
    using CsrVoidT = algoat::CSRGraph<void>;
    using CsrDoubleT = algoat::graph::CSRGraph<double>;
    static_assert(std::is_same_v<decltype(&algoat::detect_communities<void>),
                                 ResT (*)(const CsrVoidT&, MethodT, double, std::size_t)>);
    static_assert(std::is_same_v<decltype(&algoat::graph::detect_communities<double>),
                                 ResT (*)(const CsrDoubleT&, MethodT, double, std::size_t)>);
    static_assert(std::is_same_v<decltype(&algoat::leiden_community<void>),
                                 ResT (*)(const CsrVoidT&, double, std::size_t)>);
    static_assert(std::is_same_v<decltype(&algoat::louvain_community<void>),
                                 ResT (*)(const CsrVoidT&, double, std::size_t)>);

#if !defined(_MSC_VER)
    const std::vector<std::pair<algoat::VertexId, algoat::VertexId>> edges = {
        {0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {2, 3}};
    const auto g = algoat::CSRGraph<void>::build_from_edges(6, edges, false);
    const algoat::CommunityResult leiden =
        algoat::detect_communities(g, algoat::CommunityMethod::Leiden);
    EXPECT_EQ(leiden.num_communities, 2U);
    EXPECT_GT(leiden.modularity, 0.3);

    const algoat::CommunityResult louvain = algoat::graph::louvain_community(g);
    EXPECT_EQ(louvain.num_communities, 2U);
    EXPECT_GT(louvain.modularity, 0.3);
#endif
}

TEST(ModuleImportTest, SketchesQuotientFilterExport) {
    algoat::QuotientFilter<std::uint64_t, 8> qf(6);
    EXPECT_TRUE(qf.insert(42ULL));
    EXPECT_TRUE(qf.insert(42ULL));
    EXPECT_TRUE(qf.contains(42ULL));
    EXPECT_EQ(qf.count(42ULL), 2U);
    EXPECT_TRUE(qf.remove(42ULL));
    EXPECT_EQ(qf.count(42ULL), 1U);
    qf.resize(7);
    EXPECT_TRUE(qf.contains(42ULL));

    algoat::sketches::CountingQuotientFilter<std::uint64_t, 8> cqf(6);
    EXPECT_TRUE(cqf.insert(99ULL, 500ULL));
    EXPECT_TRUE(cqf.contains(99ULL));
    EXPECT_EQ(cqf.count(99ULL), 500ULL);
    EXPECT_TRUE(cqf.remove(99ULL, 200ULL));
    EXPECT_EQ(cqf.count(99ULL), 300ULL);
    cqf.resize(7);
    EXPECT_EQ(cqf.count(99ULL), 300ULL);
}

TEST(ModuleImportTest, SketchesHeavyKeeperExport) {
    algoat::HeavyKeeper<std::uint64_t, 8, 4, 256> hk;
    for (int i = 0; i < 40; ++i) {
        hk.update(10ULL);
    }
    for (int i = 0; i < 20; ++i) {
        hk.update(20ULL);
    }
    EXPECT_EQ(hk.estimate(10ULL), 40ULL);
    EXPECT_EQ(hk.estimate(20ULL), 20ULL);
    auto top = hk.top_k();
    ASSERT_EQ(top.size(), 2U);
    EXPECT_EQ(top[0].key, 10ULL);
    EXPECT_EQ(top[0].estimated_frequency, 40ULL);
    EXPECT_EQ(top[1].key, 20ULL);

    algoat::sketches::HeavyKeeper<std::string, 4, 4, 128> hk_str(1.08);
    hk_str.update("elephant", 500ULL);
    EXPECT_EQ(hk_str.estimate("elephant"), 500ULL);
    EXPECT_GT(hk_str.size_in_bytes(), 0U);
}

TEST(ModuleImportTest, SketchesCountSketchExport) {
    algoat::CountSketch<std::uint64_t, 5, 2048> cs_a;
    algoat::CountSketch<std::uint64_t, 5, 2048> cs_b;
    cs_a.update(42ULL, 100);
    cs_b.update(42ULL, -30);
    EXPECT_EQ(cs_a.estimate(42ULL), 100LL);
    EXPECT_DOUBLE_EQ(cs_a.estimate_f2(), 10000.0);
    EXPECT_DOUBLE_EQ(cs_a.inner_product(cs_b), -3000.0);
    cs_a.merge(cs_b);
    EXPECT_EQ(cs_a.estimate(42ULL), 70LL);

    algoat::sketches::CountSketch<std::string, 5, 256> cs_str;
    cs_str.update("flow_x", 25);
    EXPECT_EQ(cs_str.estimate("flow_x"), 25LL);
    cs_str.clear();
    EXPECT_EQ(cs_str.estimate("flow_x"), 0LL);
}

TEST(ModuleImportTest, SuccinctTreesExport) {
    const std::vector<std::size_t> degrees = {2, 2, 1, 0, 0, 0};
    algoat::LOUDSTree louds{std::span<const std::size_t>{degrees}};
    EXPECT_EQ(louds.node_count(), 6U);
    EXPECT_EQ(louds.first_child(0), 1U);
    EXPECT_EQ(louds.next_sibling(1), 2U);
    EXPECT_EQ(louds.parent(5), 2U);
    EXPECT_EQ(louds.degree(0), 2U);
    EXPECT_GT(louds.size_in_bytes(), 0U);

    algoat::succinct::BPTree bp{"((()())(()))"};
    EXPECT_EQ(bp.node_count(), 6U);
    EXPECT_EQ(bp.find_close(0), 11U);
    EXPECT_EQ(bp.find_open(11), 0U);
    EXPECT_EQ(bp.parent(3), 1U);
    EXPECT_EQ(bp.subtree_size(1), 3U);
    EXPECT_EQ(bp.depth(5), 2U);
    EXPECT_EQ(bp.lca(2, 3), 1U);
    EXPECT_EQ(bp.lca(2, 5), 0U);
}

TEST(ModuleImportTest, ParallelRingBufferExport) {
    algoat::SPSCQueue<int, 8> spsc;
    EXPECT_EQ(spsc.capacity(), 8U);
    EXPECT_TRUE(spsc.try_push(10));
    EXPECT_TRUE(spsc.try_push(20));
    int out = 0;
    EXPECT_TRUE(spsc.try_pop(out));
    EXPECT_EQ(out, 10);
    EXPECT_TRUE(spsc.try_pop(out));
    EXPECT_EQ(out, 20);
    EXPECT_TRUE(spsc.empty());

    algoat::parallel::MPMCQueue<std::uint64_t> mpmc(8);
    EXPECT_EQ(mpmc.capacity(), 8U);
    EXPECT_TRUE(mpmc.try_push(42ULL));
    std::uint64_t val = 0;
    EXPECT_TRUE(mpmc.try_pop(val));
    EXPECT_EQ(val, 42ULL);
    EXPECT_TRUE(mpmc.empty());
}

TEST(ModuleImportTest, ParallelWorkStealingDequeExport) {
    algoat::WorkStealingDeque<int> dq(4);
    dq.push_bottom(10);
    dq.push_bottom(20);
    dq.push_bottom(30);
    EXPECT_EQ(dq.steal_top(), 10);
    EXPECT_EQ(dq.pop_bottom(), 30);
    EXPECT_EQ(dq.pop_bottom(), 20);
    EXPECT_TRUE(dq.empty());

    algoat::parallel::WorkStealingDeque<std::string> dq_str(4);
    dq_str.push_bottom("task_a");
    auto stolen = dq_str.steal_top();
    ASSERT_TRUE(stolen.has_value());
    EXPECT_EQ(*stolen, "task_a");

    algoat::StealBackoff backoff;
    backoff.pause();
    backoff.reset();
    algoat::parallel::cpu_relax();
}

TEST(ModuleImportTest, SuccinctRIndexExport) {
    algoat::RIndex r_idx{"banana_banana"};
    EXPECT_EQ(r_idx.text_length(), 13U);
    EXPECT_GT(r_idx.run_count(), 0U);
    EXPECT_GT(r_idx.size_in_bytes(), 0U);
    EXPECT_EQ(r_idx.count("ana"), 4U);
    EXPECT_EQ(r_idx.locate("ana"), (std::vector<std::size_t>{1, 3, 8, 10}));
    EXPECT_EQ(r_idx.extract(7, 6), "banana");

    algoat::succinct::RIndex r_sub{"abracadabra"};
    EXPECT_EQ(r_sub.count("abra"), 2U);
    EXPECT_EQ(r_sub.locate("abra"), (std::vector<std::size_t>{0, 7}));
    EXPECT_EQ(r_sub.extract(4, 5), "cadab");
}

TEST(ModuleImportTest, ParallelScanAndFilterExport) {
    std::vector<int> data = {1, 2, 3, 4, 5};
    algoat::parallel_scan(data.begin(), data.end(), std::plus<>{}, 0, algoat::ScanType::Inclusive);
    EXPECT_EQ(data, (std::vector<int>{1, 3, 6, 10, 15}));

    std::vector<int> out(5, 0);
    algoat::parallel::parallel_scan_copy(data.begin(), data.end(), out.begin(), std::plus<>{}, 10,
                                         algoat::parallel::ScanType::Exclusive);
    EXPECT_EQ(out, (std::vector<int>{10, 11, 14, 20, 30}));

    auto evens =
        algoat::parallel_filter(std::span<const int>{out}, [](int x) { return x % 2 == 0; });
    EXPECT_EQ(evens, (std::vector<int>{10, 14, 20, 30}));
}

TEST(ModuleImportTest, HashMphfExport) {
    std::vector<std::uint64_t> keys;
    keys.reserve(1000U);
    for (std::uint64_t i = 0U; i < 1000U; ++i) {
        keys.push_back(i * 6364136223846793005ULL + 1442695040888963407ULL);
    }

    const algoat::MPHFConfig cfg{3.0, 13374242ULL};
    const algoat::PTHash<std::uint64_t> pt(keys.begin(), keys.end(), cfg);
    EXPECT_EQ(pt.size(), keys.size());
    EXPECT_GT(pt.size_in_bytes(), 0U);
    EXPECT_GT(pt.bits_per_key(), 0.0);

    std::vector<std::uint8_t> seen_pt(keys.size(), 0U);
    for (const auto k : keys) {
        const std::size_t idx = pt(k);
        ASSERT_LT(idx, keys.size());
        ASSERT_EQ(seen_pt[idx], 0U);
        seen_pt[idx] = 1U;
    }

    const algoat::hash::RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), 8U);
    EXPECT_EQ(rs.size(), keys.size());
    EXPECT_GT(rs.size_in_bytes(), 0U);

    std::vector<std::uint8_t> seen_rs(keys.size(), 0U);
    for (const auto k : keys) {
        const std::size_t idx = rs(k);
        ASSERT_LT(idx, keys.size());
        ASSERT_EQ(seen_rs[idx], 0U);
        seen_rs[idx] = 1U;
    }
}

TEST(ModuleImportTest, AnnProductQuantizerExport) {
    algoat::PQConfig cfg{4U, 8U, 5U, 42ULL};
    algoat::ProductQuantizer pq(16U, cfg);
    std::vector<float> data(64U * 16U, 0.0f);
    for (std::size_t i = 0U; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 7U) % 23U) * 0.25f;
    }
    pq.train(data, 64U);
    EXPECT_TRUE(pq.is_trained());
    EXPECT_EQ(pq.code_size_bytes(), 4U);

    std::vector<std::uint8_t> code(4U);
    pq.encode(std::span<const float>{data.data(), 16U}, code);
    const auto table = pq.precompute_adc_table(std::span<const float>{data.data(), 16U});
    EXPECT_GE(table.distance_to_code(code), 0.0f);

    std::vector<std::uint8_t> packed(pq.packed_quick_adc_size_bytes(1U));
    pq.pack_codes_quick_adc(code, 1U, packed);
    std::vector<float> packed_dist(1U);
    table.distance_to_packed_codes_quick_adc(packed, 1U, packed_dist);
    EXPECT_GE(packed_dist[0], 0.0f);

    algoat::ann::ProductQuantizer pq_sub(8U, algoat::ann::PQConfig{2U, 4U, 3U, 7ULL});
    EXPECT_EQ(pq_sub.dimension(), 8U);
}

TEST(ModuleImportTest, DpSmawkExport) {
    auto oracle = [](std::size_t r, std::size_t c) -> double {
        const double d = static_cast<double>(c) - static_cast<double>(r);
        return d * d;
    };
    static_assert(algoat::dp::MongeMatrixOracle<decltype(oracle), double>);

    // Avoid `const auto` on by-value std::vector returns across a C++20 module boundary to
    // sidestep GCC 14 PR c++/115062 (fixup_type_variants omits TREE_ADDRESSABLE on cv-variants).
    auto minima = algoat::dp::smawk(6, 6, oracle);
    EXPECT_EQ(minima, (std::vector<std::size_t>{0, 1, 2, 3, 4, 5}));

    auto dp_cost = [](std::size_t j, std::size_t i) -> std::int64_t {
        const auto d = static_cast<std::int64_t>(i - j);
        return d * d + 4;
    };
    auto dp = algoat::dp::monge_dp_1d(5, dp_cost, std::int64_t{0});
    EXPECT_EQ(dp, (std::vector<std::int64_t>{0, 5, 8, 13, 16}));
}

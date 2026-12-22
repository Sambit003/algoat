module;

// Enforce scalar profiler fallback inside module BMI compilation across all compilers (including
// Clang 18) to prevent Highway static inline template exposures and LoadU overload resolution
// failures.
#define ALGOAT_SIMD_PROFILER_SCALAR_ONLY 1

// Enforce scalar quicksort fallback inside module BMI compilation across all compilers (including
// Clang 18) to prevent hardware vector intrinsic exposure without immintrin.h inclusion.
#define ALGOAT_VQSORT_SCALAR_ONLY 1

// Enforce scalar SIMD k-ary search fallback inside module BMI compilation across all compilers
// (including Clang 18) to prevent hardware vector intrinsic exposure without immintrin.h inclusion.
#define ALGOAT_SIMD_SEARCH_SCALAR_ONLY 1

// Enforce scalar Static B-Tree rank fallback inside module BMI compilation across all compilers
// (including Clang 18) to prevent GMF immintrin.h internal-linkage intrinsic lookup failures.
#define ALGOAT_STATIC_BTREE_SCALAR_ONLY 1
#define ALGOAT_SIMD_SORTING_NETWORK_SCALAR_ONLY 1
#define ALGOAT_RSTAR_SCALAR_ONLY 1
#define ALGOAT_COMMUNITY_SCALAR_ONLY 1
#define ALGOAT_QUOTIENT_FILTER_SCALAR_ONLY 1
#define ALGOAT_HEAVY_KEEPER_SCALAR_ONLY 1
#define ALGOAT_COUNT_SKETCH_SCALAR_ONLY 1
#define ALGOAT_PARALLEL_SCAN_SCALAR_ONLY 1
#define ALGOAT_PRODUCT_QUANTIZER_SCALAR_ONLY 1

// Suppress non-exported GMF `using`-declarations for non-function entities so GCC 14 emits
// top-level `export namespace` bindings into the C++20 module CMI (PR c++/114683).
#define ALGOAT_BUILDING_MODULE 1

// Global Module Fragment (GMF): only preprocessor directives and non-modular includes
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <compare>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// Include library internal implementations within the GMF to preserve global external linkage
#include <algoat/algoat.hpp>
#include <algoat/ann/ann.hpp>
#include <algoat/core/config.hpp>
#include <algoat/core/config_manager.hpp>
#include <algoat/core/dispatcher.hpp>
#include <algoat/core/hardware_topology.hpp>
#include <algoat/core/registry.hpp>
#include <algoat/core/scratch_buffer.hpp>
#include <algoat/core/traits.hpp>
#include <algoat/dp/aho_corasick.hpp>
#include <algoat/dp/alignment.hpp>
#include <algoat/dp/levenshtein.hpp>
#include <algoat/dp/smawk.hpp>
#include <algoat/geometry/bentley_ottmann.hpp>
#include <algoat/geometry/convex_hull.hpp>
#include <algoat/geometry/delaunay.hpp>
#include <algoat/geometry/kdtree.hpp>
#include <algoat/geometry/lbvh.hpp>
#include <algoat/geometry/polygon.hpp>
#include <algoat/geometry/polygon_boolean.hpp>
#include <algoat/geometry/predicates.hpp>
#include <algoat/geometry/rstar_tree.hpp>
#include <algoat/geometry/smallest_enclosing_ball.hpp>
#include <algoat/graph/biconnectivity.hpp>
#include <algoat/graph/bipartite_matching.hpp>
#include <algoat/graph/centrality.hpp>
#include <algoat/graph/community.hpp>
#include <algoat/graph/csr_graph.hpp>
#include <algoat/graph/d_ary_heap.hpp>
#include <algoat/graph/disjoint_set.hpp>
#include <algoat/graph/global_min_cut.hpp>
#include <algoat/graph/link_cut_tree.hpp>
#include <algoat/graph/max_flow.hpp>
#include <algoat/graph/mst.hpp>
#include <algoat/graph/network_simplex.hpp>
#include <algoat/graph/scc.hpp>
#include <algoat/graph/shortest_path.hpp>
#include <algoat/hash/hash.hpp>
#include <algoat/hash/mphf.hpp>
#include <algoat/meta/policy.hpp>
#include <algoat/meta/simd_sorting_network.hpp>
#include <algoat/meta/sorting_network.hpp>
#include <algoat/meta/static_search.hpp>
#include <algoat/meta/static_select.hpp>
#include <algoat/meta/static_sort.hpp>
#include <algoat/numerics/bigint.hpp>
#include <algoat/numerics/fft.hpp>
#include <algoat/numerics/float16_sort.hpp>
#include <algoat/numerics/hilbert.hpp>
#include <algoat/numerics/hybrid_sfc.hpp>
#include <algoat/numerics/matmul.hpp>
#include <algoat/numerics/morton.hpp>
#include <algoat/parallel/parallel.hpp>
#include <algoat/searching/searching.hpp>
#include <algoat/selection/selection.hpp>
#include <algoat/sketches/sketches.hpp>
#include <algoat/sorting/boolean_sort.hpp>
#include <algoat/sorting/sorting.hpp>
#include <algoat/strings/burstsort.hpp>
#include <algoat/strings/multikey_quicksort.hpp>
#include <algoat/strings/substring_search.hpp>
#include <algoat/succinct/succinct.hpp>
#include <algoat/utils.hpp>

export module algoat;

// ISO C++20 Clause 10: "export using namespace algoat;" is ill-formed.
// Must export declarations explicitly via exported namespace blocks:
export namespace algoat {
// Primary public API
using algoat::BBitMinHash;
using algoat::BipartiteGraph;
using algoat::BipartiteMatchingResult;
using algoat::branchless_lower_bound;
using algoat::BranchlessBinarySearch;
using algoat::CircleLocation;
using algoat::clamp;
using algoat::ConcurrentDisjointSet;
using algoat::CountMinSketch;
using algoat::DelaunayTriangulation2D;
using algoat::DisjointSetUnion;
using algoat::DynamicMedian;
using algoat::EdgeIndex;
using algoat::find_all_substrings;
using algoat::find_substring;
using algoat::FlowEdge;
using algoat::FMIndex;
using algoat::FMIndexConfig;
using algoat::FractionalCascading;
using algoat::galloping_search;
using algoat::GallopingSearch;
using algoat::get_dispatcher;
using algoat::get_global_config;
using algoat::HyperLogLog;
using algoat::incircle;
using algoat::insphere;
using algoat::k_way_merge;
using algoat::load_global_config;
using algoat::LoserTree;
using algoat::LSHIndex;
using algoat::MaxFlowEngine;
using algoat::MaxFlowResult;
using algoat::MinimumSpanningTreeEngine;
using algoat::MSTEdge;
using algoat::MSTResult;
using algoat::nth_element;
using algoat::orient2d;
using algoat::orient3d;
using algoat::Orientation;
using algoat::Point2D;
using algoat::Point3D;
using algoat::RankSelectBitVector;
using algoat::RoaringBitmap;
using algoat::search;
using algoat::search_pattern;
using algoat::select_optimal;
using algoat::simd_kary_search;
using algoat::SIMDKarySearch;
using algoat::SIMDKarySearchTree;
using algoat::SimHash;
using algoat::sliding_window_median;
using algoat::SlidingWindowMedian;
using algoat::sort;
using algoat::SpaceFillingCurve;
using algoat::SpaceSaving;
using algoat::SpaceSavingHeavyHitters;
using algoat::top_k_sorted;
using algoat::top_k_unsorted;
using algoat::Triangle;
using algoat::VertexId;
using algoat::VoronoiCell;
using algoat::core::SearchHint;
using BooleanOp = algoat::geometry::BooleanOp;
template <algoat::geometry::Point2DLike PointType = std::array<double, 2>>
using BooleanPolygon = algoat::geometry::BooleanPolygon<PointType>;
template <algoat::geometry::Point2DLike PointType = std::array<double, 2>>
using MultiPolygon = algoat::geometry::MultiPolygon<PointType>;
using algoat::geometry::Point2DLike;
using algoat::geometry::polygon_boolean;
using algoat::geometry::polygon_difference;
using algoat::geometry::polygon_intersection;
using algoat::geometry::polygon_union;
using algoat::geometry::polygon_xor;
template <typename T = double, std::size_t Dim = 2>
using BoundingBox = algoat::geometry::BoundingBox<T, Dim>;
template <typename ValueType, typename T = double, std::size_t Dim = 2, std::size_t MaxEntries = 16>
using RStarTree = algoat::geometry::RStarTree<ValueType, T, Dim, MaxEntries>;
template <typename T = double> using LineSegment = algoat::geometry::LineSegment<T>;
template <typename T = double> using IntersectionResult = algoat::geometry::IntersectionResult<T>;
using algoat::geometry::bentley_ottmann;
using algoat::geometry::count_intersections;
template <typename T = double, std::size_t Dim = 2>
using BoundingSphere = algoat::geometry::BoundingSphere<T, Dim>;
using algoat::geometry::smallest_enclosing_ball;
using algoat::geometry::smallest_enclosing_circle;
template <typename CostType = int64_t, typename CapacityType = int64_t>
using NetworkSimplex = algoat::graph::NetworkSimplex<CostType, CapacityType>;
template <typename ValueType = int64_t> using LinkCutTree = algoat::graph::LinkCutTree<ValueType>;
template <typename WeightType = void> using CSRGraph = algoat::graph::CSRGraph<WeightType>;
using algoat::graph::CSRGraphConcept;
using BiconnectivityResult = algoat::graph::BiconnectivityResult;
using BridgeBlockTree = algoat::graph::BridgeBlockTree;
using BlockCutTree = algoat::graph::BlockCutTree;
using algoat::graph::build_block_cut_tree;
using algoat::graph::build_bridge_block_tree;
using algoat::graph::find_biconnectivity;
template <typename WeightType = int64_t>
using GlobalMinCutResult = algoat::graph::GlobalMinCutResult<WeightType>;
using algoat::graph::global_min_cut;
using CommunityResult = algoat::graph::CommunityResult;
using CommunityMethod = algoat::graph::CommunityMethod;
using algoat::graph::detect_communities;
using algoat::graph::leiden_community;
using algoat::graph::louvain_community;
template <typename KeyType = std::uint64_t, std::size_t RemainderBits = 8>
using QuotientFilter = algoat::sketches::QuotientFilter<KeyType, RemainderBits>;
template <typename KeyType = std::uint64_t, std::size_t RemainderBits = 8>
using CountingQuotientFilter = algoat::sketches::CountingQuotientFilter<KeyType, RemainderBits>;
template <typename KeyType = std::uint64_t, std::size_t K = 100, std::size_t Depth = 4,
          std::size_t Width = 2048>
using HeavyKeeper = algoat::sketches::HeavyKeeper<KeyType, K, Depth, Width>;
template <typename KeyType = std::uint64_t, std::size_t Depth = 5, std::size_t Width = 2048>
using CountSketch = algoat::sketches::CountSketch<KeyType, Depth, Width>;
using LOUDSTree = algoat::succinct::LOUDSTree;
using BPTree = algoat::succinct::BPTree;
using RIndex = algoat::succinct::RIndex;
using MPHFConfig = algoat::hash::MPHFConfig;
template <typename Key, typename Hash = std::hash<Key>>
using PTHash = algoat::hash::PTHash<Key, Hash>;
template <typename Key, typename Hash = std::hash<Key>>
using RecSplit = algoat::hash::RecSplit<Key, Hash>;
template <typename T, std::size_t Capacity>
using SPSCQueue = algoat::parallel::SPSCQueue<T, Capacity>;
template <typename T> using MPMCQueue = algoat::parallel::MPMCQueue<T>;
template <typename Task> using WorkStealingDeque = algoat::parallel::WorkStealingDeque<Task>;
using StealBackoff = algoat::parallel::StealBackoff;
using ScanType = algoat::parallel::ScanType;
using algoat::parallel::parallel_filter;
using algoat::parallel::parallel_scan;
using algoat::parallel::parallel_scan_copy;
using PQConfig = algoat::ann::PQConfig;
using ProductQuantizer = algoat::ann::ProductQuantizer;

namespace graph {
using algoat::graph::betweenness_centrality;
using algoat::graph::BiconnectivityResult;
using algoat::graph::BipartiteGraph;
using algoat::graph::BipartiteMatchingResult;
using algoat::graph::BlockCutTree;
using algoat::graph::BridgeBlockTree;
using algoat::graph::build_block_cut_tree;
using algoat::graph::build_bridge_block_tree;
using algoat::graph::CentralityResult;
using algoat::graph::CommunityMethod;
using algoat::graph::CommunityResult;
using algoat::graph::ConcurrentDisjointSet;
using algoat::graph::CSRGraph;
using algoat::graph::CSRGraphConcept;
using algoat::graph::d_ary_heap;
using algoat::graph::DAryHeap;
using algoat::graph::degree_centrality;
using algoat::graph::detect_communities;
using algoat::graph::DisjointSetUnion;
using algoat::graph::EdgeIndex;
using algoat::graph::find_biconnectivity;
using algoat::graph::FlowEdge;
using algoat::graph::global_min_cut;
using algoat::graph::GlobalMinCutResult;
using algoat::graph::leiden_community;
using algoat::graph::LinkCutTree;
using algoat::graph::louvain_community;
using algoat::graph::MaxFlowEngine;
using algoat::graph::MaxFlowResult;
using algoat::graph::MinimumSpanningTreeEngine;
using algoat::graph::MSTEdge;
using algoat::graph::MSTResult;
using algoat::graph::NetworkSimplex;
using algoat::graph::pagerank;
using algoat::graph::PageRankConfig;
using algoat::graph::PageRankResult;
using algoat::graph::SCCResult;
using algoat::graph::ShortestPathEngine;
using algoat::graph::ShortestPathResult;
using algoat::graph::strongly_connected_components;
using algoat::graph::StronglyConnectedComponents;
using algoat::graph::VertexId;
} // namespace graph

namespace selection {
using algoat::selection::DynamicMedian;
using algoat::selection::multi_select;
using algoat::selection::nth_element;
using algoat::selection::pdqselect;
using algoat::selection::quantiles;
using algoat::selection::select_optimal;
using algoat::selection::sliding_window_median;
using algoat::selection::SlidingWindowMedian;
using algoat::selection::top_k_sorted;
using algoat::selection::top_k_unsorted;
} // namespace selection

namespace concepts {
using algoat::concepts::Float16;
using algoat::concepts::Float16OrInt16;
using algoat::concepts::Int16;
using algoat::concepts::Size16Bit;
} // namespace concepts

namespace core {
using algoat::core::AlgoConfig;
using algoat::core::CacheProperties;
using algoat::core::ConfigManager;
using algoat::core::DataTraits;
using algoat::core::Dispatcher;
using algoat::core::HardwareTopology;
using algoat::core::load_config;
using algoat::core::Registry;
using algoat::core::ScratchBuffer;
using algoat::core::SearchHint;
using algoat::core::StackArena;
} // namespace core

namespace meta {
using algoat::meta::branching_facet;
using algoat::meta::IsPolicyChain;
using algoat::meta::IsPolicyTag;
using algoat::meta::kernel_facet;
using algoat::meta::memory_facet;
using algoat::meta::order_facet;
using algoat::meta::PolicyChain;
using algoat::meta::PolicyDescriptor;
using algoat::meta::prefetch_facet;
using algoat::meta::search_layout_facet;
using algoat::meta::SearchPolicyDescriptor;
using algoat::meta::selection_guarantee_facet;
using algoat::meta::selection_kernel_facet;
using algoat::meta::SelectPolicyDescriptor;
using algoat::meta::SIMDSortingNetwork;
using algoat::meta::sort_simd_network;
using algoat::meta::SortingNetworkTable;
using algoat::meta::stability_facet;
using algoat::meta::static_search;
using algoat::meta::static_select;
using algoat::meta::static_sort;
using algoat::meta::TagApplicableTo;

namespace policy {
using algoat::meta::policy::branchless;
using algoat::meta::policy::branchless_t;
using algoat::meta::policy::eytzinger;
using algoat::meta::policy::eytzinger_t;
using algoat::meta::policy::floyd_rivest;
using algoat::meta::policy::floyd_rivest_t;
using algoat::meta::policy::force_radix;
using algoat::meta::policy::force_radix_t;
using algoat::meta::policy::galloping;
using algoat::meta::policy::galloping_t;
using algoat::meta::policy::guaranteed_linear;
using algoat::meta::policy::guaranteed_linear_t;
using algoat::meta::policy::in_place;
using algoat::meta::policy::in_place_t;
using algoat::meta::policy::introselect;
using algoat::meta::policy::introselect_t;
using algoat::meta::policy::nearly_sorted;
using algoat::meta::policy::nearly_sorted_t;
using algoat::meta::policy::no_prefetch;
using algoat::meta::policy::no_prefetch_t;
using algoat::meta::policy::prefetch;
using algoat::meta::policy::prefetch_t;
using algoat::meta::policy::stable;
using algoat::meta::policy::stable_t;
using algoat::meta::policy::static_btree;
using algoat::meta::policy::static_btree_t;
using algoat::meta::policy::operator|;
} // namespace policy
} // namespace meta

namespace numerics {
using algoat::numerics::BigInt;
using algoat::numerics::convolve_fft;
using algoat::numerics::fft_1d;
using algoat::numerics::fft_2d;
using algoat::numerics::FFTDirection;
using algoat::numerics::Float16Compare;
using algoat::numerics::float_to_hilbert2d;
using algoat::numerics::float_to_morton;
using algoat::numerics::ifft_1d;
using algoat::numerics::irfft_1d;
using algoat::numerics::make_matrix;
using algoat::numerics::matmul_cache_oblivious;
using algoat::numerics::matmul_parallel;
using algoat::numerics::matmul_strassen;
using algoat::numerics::MatrixView;
using algoat::numerics::morton_interleave;
using algoat::numerics::MortonCompare;
using algoat::numerics::next_pow2;
using algoat::numerics::precompute_twiddles;
using algoat::numerics::rfft_1d;
using algoat::numerics::sort_complex_hybrid;
using algoat::numerics::sort_complex_morton;
using algoat::numerics::sort_float16;
} // namespace numerics

namespace sorting {
using algoat::sorting::boolean_sort;
using algoat::sorting::sort_boolean;
using algoat::sorting::SortAlgorithm;
using algoat::sorting::SortVariant;

// Free-function sorting templates
using algoat::sorting::bitonicsort;
using algoat::sorting::blocksort;
using algoat::sorting::bubblesort;
using algoat::sorting::bucketsort;
using algoat::sorting::combsort;
using algoat::sorting::countingsort;
using algoat::sorting::crumsort;
using algoat::sorting::cyclesort;
using algoat::sorting::fluxsort;
using algoat::sorting::gnomesort;
using algoat::sorting::grailsort;
using algoat::sorting::heapsort;
using algoat::sorting::hilbert_sort;
using algoat::sorting::insertionsort;
using algoat::sorting::introsort;
using algoat::sorting::ips4o;
using algoat::sorting::ips4o_parallel_sort;
using algoat::sorting::k_way_merge;
using algoat::sorting::LoserTree;
using algoat::sorting::mergesort;
using algoat::sorting::pdqsort;
using algoat::sorting::pigeonholesort;
using algoat::sorting::quicksort;
using algoat::sorting::radixsort;
using algoat::sorting::radixsort_inplace_msd;
using algoat::sorting::radixsort_lsd;
using algoat::sorting::radixsort_msd;
using algoat::sorting::selectionsort;
using algoat::sorting::shellsort;
using algoat::sorting::ska_sort;
using algoat::sorting::timsort;
using algoat::sorting::vqsort;

// Struct algorithm types
using algoat::sorting::BitonicSort;
using algoat::sorting::BlockSort;
using algoat::sorting::BubbleSort;
using algoat::sorting::BucketSort;
using algoat::sorting::CombSort;
using algoat::sorting::CountingSort;
using algoat::sorting::CrumSort;
using algoat::sorting::CycleSort;
using algoat::sorting::FluxSort;
using algoat::sorting::GnomeSort;
using algoat::sorting::GrailSort;
using algoat::sorting::HeapSort;
using algoat::sorting::HilbertSort;
using algoat::sorting::InsertionSort;
using algoat::sorting::IntroSort;
using algoat::sorting::Ips4oSort;
using algoat::sorting::IPS4OSort;
using algoat::sorting::MergeSort;
using algoat::sorting::PdqSort;
using algoat::sorting::PDQSort;
using algoat::sorting::PigeonholeSort;
using algoat::sorting::QuickSort;
using algoat::sorting::RadixSortInPlaceMSD;
using algoat::sorting::RadixSortLSD;
using algoat::sorting::RadixSortMSD;
using algoat::sorting::SelectionSort;
using algoat::sorting::ShellSort;
using algoat::sorting::SkaSort;
using algoat::sorting::TimSort;
using algoat::sorting::VQSort;
} // namespace sorting

namespace searching {
using algoat::searching::SearchAlgorithm;
using algoat::searching::SearchVariant;

// Free-function searching templates
using algoat::searching::adaptive_binary_search;
using algoat::searching::binary_search;
using algoat::searching::branchless_lower_bound;
using algoat::searching::galloping_search;
using algoat::searching::hybrid_interpolation_search;
using algoat::searching::interpolation_search;
using algoat::searching::linear_search;
using algoat::searching::simd_kary_search;

// Struct algorithm types & trees
using algoat::searching::AdaptiveBinarySearch;
using algoat::searching::BinarySearch;
using algoat::searching::BranchlessBinarySearch;
using algoat::searching::EytzingerSearchTree;
using algoat::searching::FractionalCascading;
using algoat::searching::GallopingSearch;
using algoat::searching::HybridInterpolationSearch;
using algoat::searching::InterpolationSearch;
using algoat::searching::LinearSearch;
using algoat::searching::SIMDKarySearch;
using algoat::searching::SIMDKarySearchTree;
using algoat::searching::StaticBTree;
} // namespace searching

namespace strings {
using algoat::strings::burstsort;
using algoat::strings::find_all_substrings;
using algoat::strings::find_substring;
using algoat::strings::multikey_quicksort;
using algoat::strings::search_pattern;
} // namespace strings

namespace geometry {
using algoat::geometry::AABB;
using algoat::geometry::bentley_ottmann;
using algoat::geometry::BooleanOp;
using algoat::geometry::BooleanPolygon;
using algoat::geometry::BoundingBox;
using algoat::geometry::BoundingSphere;
using algoat::geometry::BVHNode;
using algoat::geometry::CircleLocation;
using algoat::geometry::convex_hull_2d_andrew;
using algoat::geometry::convex_hull_2d_chan;
using algoat::geometry::convex_hull_3d_quickhull;
using algoat::geometry::count_intersections;
using algoat::geometry::DelaunayTriangulation2D;
using algoat::geometry::incircle;
using algoat::geometry::InclusionRule;
using algoat::geometry::insphere;
using algoat::geometry::IntersectionResult;
using algoat::geometry::KDTree;
using algoat::geometry::LBVH;
using algoat::geometry::LineSegment;
using algoat::geometry::MetricType;
using algoat::geometry::MultiPolygon;
using algoat::geometry::orient2d;
using algoat::geometry::orient3d;
using algoat::geometry::Orientation;
using algoat::geometry::Point2D;
using algoat::geometry::Point2DLike;
using algoat::geometry::Point3D;
using algoat::geometry::Polygon;
using algoat::geometry::Polygon2D;
using algoat::geometry::polygon_boolean;
using algoat::geometry::polygon_difference;
using algoat::geometry::polygon_intersection;
using algoat::geometry::polygon_union;
using algoat::geometry::polygon_xor;
using algoat::geometry::PolygonInclusion;
using algoat::geometry::Polyhedron3D;
using algoat::geometry::Ray;
using algoat::geometry::RStarTree;
using algoat::geometry::smallest_enclosing_ball;
using algoat::geometry::smallest_enclosing_circle;
using algoat::geometry::SpatialPoint;
using algoat::geometry::Triangle;
using algoat::geometry::VoronoiCell;

namespace boolean {
using BooleanOp = algoat::geometry::BooleanOp;
template <algoat::geometry::Point2DLike PointType = std::array<double, 2>>
using BooleanPolygon = algoat::geometry::BooleanPolygon<PointType>;
template <algoat::geometry::Point2DLike PointType = std::array<double, 2>>
using MultiPolygon = algoat::geometry::MultiPolygon<PointType>;
using algoat::geometry::Point2DLike;
using algoat::geometry::polygon_boolean;
using algoat::geometry::polygon_difference;
using algoat::geometry::polygon_intersection;
using algoat::geometry::polygon_union;
using algoat::geometry::polygon_xor;
using algoat::geometry::boolean::Polygon;
} // namespace boolean
} // namespace geometry

namespace sketches {
using algoat::sketches::BBitMinHash;
using algoat::sketches::CountingQuotientFilter;
using algoat::sketches::CountMinSketch;
using algoat::sketches::CountSketch;
using algoat::sketches::DDSketch;
using algoat::sketches::HeavyKeeper;
using algoat::sketches::HyperLogLog;
using algoat::sketches::LSHIndex;
using algoat::sketches::QuotientFilter;
using algoat::sketches::SimHash;
using algoat::sketches::SpaceSaving;
using algoat::sketches::SpaceSavingHeavyHitters;
using algoat::sketches::TDigest;
} // namespace sketches

namespace hash {
using algoat::hash::ByteSpannable;
using algoat::hash::highway_hash_128;
using algoat::hash::highway_hash_256;
using algoat::hash::highway_hash_64;
using algoat::hash::HighwayKey;
using algoat::hash::MPHFConfig;
using algoat::hash::PTHash;
using algoat::hash::RecSplit;
using algoat::hash::wyhash;
using algoat::hash::WyHasher;
using algoat::hash::xxhash3_128;
using algoat::hash::xxhash3_64;
using algoat::hash::XxHash3Hasher;
} // namespace hash

namespace succinct {
using algoat::succinct::BPTree;
using algoat::succinct::FMIndex;
using algoat::succinct::FMIndexConfig;
using algoat::succinct::LOUDSTree;
using algoat::succinct::RankSelectBitVector;
using algoat::succinct::RIndex;
using algoat::succinct::RoaringBitmap;
using algoat::succinct::WaveletMatrix;
} // namespace succinct

namespace dp {
using algoat::dp::AcMatch;
using algoat::dp::AhoCorasick;
using algoat::dp::Alignment;
using algoat::dp::AlignmentResult;
using algoat::dp::EditOp;
using algoat::dp::GapPenalty;
using algoat::dp::lcs_length;
using algoat::dp::levenshtein_align;
using algoat::dp::levenshtein_batch;
using algoat::dp::levenshtein_distance;
using algoat::dp::levenshtein_within_k;
using algoat::dp::monge_dp_1d;
using algoat::dp::MongeMatrixOracle;
using algoat::dp::needleman_wunsch;
using algoat::dp::ScoringMatrix;
using algoat::dp::smawk;
using algoat::dp::smith_waterman;
using algoat::dp::smith_waterman_batch;
using algoat::dp::smith_waterman_score;
} // namespace dp

namespace parallel {
using algoat::parallel::cpu_relax;
using algoat::parallel::MPMCQueue;
using algoat::parallel::parallel_filter;
using algoat::parallel::parallel_scan;
using algoat::parallel::parallel_scan_copy;
using algoat::parallel::ScanType;
using algoat::parallel::SPSCQueue;
using algoat::parallel::StealBackoff;
using algoat::parallel::WorkStealingDeque;
} // namespace parallel

namespace ann {
using algoat::ann::PQConfig;
using algoat::ann::ProductQuantizer;
} // namespace ann
} // namespace algoat

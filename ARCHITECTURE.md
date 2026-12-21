# Algoat: Architecture & Contributor Guide

Welcome to the internal architectural documentation for **Algoat**. This guide is designed to help developers and open-source contributors understand the internal design patterns, data flow, domain-specific algorithms, and contribution workflows of the library.

---

## 1. High-Level Architecture Overview

Algoat provides a **dual-dispatch paradigm** catering to both runtime and compile-time data invariants:
1. **Dynamic Heuristic Dispatch (`algoat::sort`, `algoat::search`)**: Built on a **Registry + Dispatcher** architecture that avoids virtual method table (`vtable`) overhead by leveraging C++20 concepts, `std::variant`, and `std::visit`.
2. **Zero-Overhead Static Dispatch (`algoat::meta::static_sort`)**: Complete compile-time resolution with $O(0)$ dispatch cycles, direct kernel inlining, and dead-code elimination (DCE) via ISO C++20 structural NTTP policies and declarative tag chains (`operator|`).

```mermaid
graph TD
    UserCode["Client Code (C++ / Python)"] --> Mode{"Dispatch Route"}
    Mode -- "Dynamic Dispatch" --> Entry["Public API (algoat::sort, algoat::search)"]
    Mode -- "Compile-Time Static Sort" --> StaticEntry["algoat::meta::static_sort&lt;Desc&gt;(span, policy)"]

    subgraph "Dynamic Dispatch Engine"
        Entry --> Dispatcher["algoat::core::Dispatcher"]
        Dispatcher --> Traits["DataTraits analyze(span)"]
        Dispatcher --> Config["AlgoConfig (JSON overrides)"]
        Dispatcher --> Registry["Registry&lt;SortVariant&gt;"]
        Registry --> Visit["std::visit(lambda, variant)"]
        Visit --> SortAlgos["Sorting Algorithms (IntroSort, TimSort, etc.)"]
        Visit --> SearchAlgos["Searching Algorithms (Binary, Interpolation, etc.)"]
    end

    subgraph "Zero-Overhead Static Dispatch Engine"
        StaticEntry --> StaticRules{"Compile-Time Rules (NTTP Desc + Extent N)"}
        StaticRules -- "N <= 16" --> Network["Inlined Batcher Sorting Network"]
        StaticRules -- "stable & in_place" --> Block["Direct Inlined BlockSort"]
        StaticRules -- "force_radix" --> Radix["Direct Inlined RadixSort"]
        StaticRules -- "nearly_sorted" --> Tim["Direct Inlined TimSort"]
        StaticRules -- "default" --> Intro["Direct Inlined IntroSort"]
    end
```

---

## 2. Core Engine Components

### 2.1 Data Profiling (`algoat::core::DataTraits`)
Located in [`include/algoat/core/traits.hpp`](include/algoat/core/traits.hpp).

Before dispatching to a sorting or searching algorithm, Algoat performs a single $O(N)$ pass over the input data using `algoat::core::analyze(data)`. This calculates:
- **`size`**: Number of elements.
- **`sortedness_ratio`**: Computed as $\frac{\text{count}(data[i-1] \le data[i])}{N - 1}$. A ratio of `1.0` means fully sorted in ascending order; `<= 0.10` indicates reverse-sorted data.
- **`has_duplicates`**: Boolean indicating whether any adjacent duplicate elements were detected.

### 2.2 Algorithm Registry (`algoat::core::Registry`)
Located in [`include/algoat/core/registry.hpp`](include/algoat/core/registry.hpp).

The `Registry<VariantType>` class stores string-to-factory mappings (`std::function<VariantType()>`).
- Avoids dynamic casting and class inheritance hierarchies.
- Enables string-based algorithm lookup with compile-time type safety.
- Instantiates algorithm structs stored directly in a `std::variant`.

### 2.3 Heuristic Dispatcher (`algoat::core::Dispatcher`)
Located in [`include/algoat/core/dispatcher.hpp`](include/algoat/core/dispatcher.hpp) and [`src/core/dispatcher.cpp`](src/core/dispatcher.cpp).

*Note: Domain-specific data types (e.g., `bool`, `std::complex`) that require highly specialized routing and cannot participate in dynamic profiling bypass the standard dynamic registry. These types are intentionally intercepted at compile-time via C++20 `if constexpr` concepts to avoid performance overhead.*

When `algoat::sort(span)` or `algoat::search(span, target)` is called with `"auto"` configuration (the default), the dispatcher executes this decision tree:

```mermaid
flowchart TD
    Start["Input span&lt;T&gt;"] --> Analyze["analyze(data) -> DataTraits"]
    Analyze --> CheckSize{"size < small_threshold (32)?"}
    CheckSize -- Yes --> Insertion["InsertionSort"]
    CheckSize -- No --> CheckSorted{"sortedness >= 0.90 or <= 0.10?"}
    CheckSorted -- Yes --> Tim["TimSort"]
    CheckSorted -- No --> CheckIntegral{"is_integral_v&lt;T&gt; and size > 10,000?"}
    CheckIntegral -- Yes --> Radix["RadixSortLSD"]
    CheckIntegral -- No --> Intro["IntroSort (Default Hybrid)"]
```

### 2.4 Hardware Topology & Cache Auto-Tuning (`algoat::core::HardwareTopology`)
Located in [`include/algoat/core/hardware_topology.hpp`](include/algoat/core/hardware_topology.hpp) and [`src/core/hardware_topology.cpp`](src/core/hardware_topology.cpp).

`HardwareTopology` is a thread-safe cached singleton evaluated once on startup that exposes runtime CPU cache geometry (`l1d_cache_size()`, `l2_cache_size()`, `l3_cache_size()`, `cache_line_size()`, `CacheProperties`) and OS-verified vector instruction set flags (`has_avx2()`, `has_avx512f()`, `has_bmi2()`, `has_neon()`):
- **x86-64:** Probes CPUID Leaf `01H`/`07H` gated on `OSXSAVE` + `XGETBV` (`XCR0` validation), Intel deterministic cache Leaf `04H`, and AMD extended cache leaves (`8000001DH`, `80000005H`/`06H`).
- **POSIX / macOS / Windows:** Cross-checks or falls back to `sysconf` (Linux), `sysctlbyname` including `hw.perflevel*` (macOS/Apple Silicon), and `GetLogicalProcessorInformationEx` (Windows).
- **Dynamic Block Sizing:** `optimal_l1_block_elements<T>(l1_fraction)` sizes working buffers to fit within `(l1d_cache_size() * l1_fraction) / sizeof(T)` without floating-point UB.

---

## 3. Compile-Time Algorithm Selector & Policy Chains

Located in [`include/algoat/meta/`](include/algoat/meta/).

When data properties (such as stability requirements, fixed buffer extent, memory layout, or worst-case complexity guarantees) are established at compile time, `algoat::meta::static_sort`, `algoat::meta::static_search`, and `algoat::meta::static_select` completely bypass runtime dynamic profiling, registry lookups, and branch table jumps.

### 3.1 C++20 Structural Class NTTPs (`PolicyDescriptor`, `SearchPolicyDescriptor`, `SelectPolicyDescriptor`)
ISO C++20 §13.2 [temp.param]p7 allows classes with public, non-mutable data members and defaulted equality comparisons to serve as Non-Type Template Parameters:

```cpp
struct PolicyDescriptor {
    bool stable = false;
    bool in_place = true;
    bool nearly_sorted = false;
    bool force_radix = false;

    constexpr bool operator==(const PolicyDescriptor&) const = default;
};

struct SearchPolicyDescriptor {
    bool branchless = false;
    bool prefetch = true;
    bool eytzinger = false;
    bool static_btree = false;
    bool galloping = false;

    constexpr bool operator==(const SearchPolicyDescriptor&) const = default;
};

struct SelectPolicyDescriptor {
    bool in_place = true;
    bool guaranteed_linear = true;
    bool floyd_rivest = false;
    bool branchless = false;

    constexpr bool operator==(const SelectPolicyDescriptor&) const = default;
};
```

Callers can pass descriptors directly as template arguments:
```cpp
algoat::meta::static_sort<PolicyDescriptor{.stable = true, .in_place = true}>(span);
auto idx = algoat::meta::static_search<SearchPolicyDescriptor{.branchless = true, .prefetch = true}>(span, target);
auto it = algoat::meta::static_select<SelectPolicyDescriptor{.branchless = true}>(span, k);
```

### 3.2 Declarative Policy Tag Algebra (`PolicyChain`)
To provide intuitive, ergonomic syntax at call sites, Algoat defines declarative singleton tags composed via bitwise OR (`operator|`):
* **Sorting**: `stable` / `unstable` (`stability_facet`), `in_place` / `out_of_place` (`memory_facet`), `nearly_sorted` (`order_facet`), `force_radix` (`kernel_facet`)
* **Searching**: `prefetch` / `no_prefetch` (`prefetch_facet`), `branchless` (`branching_facet`, shared with selection), `eytzinger` / `static_btree` / `galloping` (`search_layout_facet`)
* **Selection**: `in_place` (`memory_facet`, shared with sorting), `introselect` / `guaranteed_linear` (`selection_guarantee_facet`), `floyd_rivest` (`selection_kernel_facet`), `branchless` (`branching_facet`)

The resulting `PolicyChain<Tags...>` type validates policy invariants at compile time:
* **Duplicate & Cross-Domain Rejection**: Fold expressions reject duplicate tags (`p::stable | p::stable`) and incompatible cross-domain chains (e.g., passing `p::stable` to `static_search`).
* **Facet & Semantic Conflict Rejection**: Conflicting tags (`p::eytzinger | p::static_btree`, `p::branchless | p::galloping`, `p::floyd_rivest | p::branchless`, `p::floyd_rivest | p::introselect`) trigger clean `static_assert` diagnostics.
* **Zero-Overhead Conversion**: `PolicyChain` converts at `constexpr` time to `PolicyDescriptor`, `SearchPolicyDescriptor`, or `SelectPolicyDescriptor` for static dispatch.

### 3.3 Compile-Time Algorithm Selection Hierarchies
1. **`algoat::meta::static_sort(span, policy)`** statically routes using `if constexpr`:
   * **$N \le 1$ Base Case**: Compile-time no-op.
   * **Fixed-Extent Small Arrays ($2 \le N \le 16$)**: Batcher odd-even sorting networks (`SortingNetworkTable<N>`) if non-stable/scalar; `insertionsort` if stable.
   * **Forced Radix (`force_radix == true`)**: Statically asserts integral non-`bool` types; inlines `radixsort_lsd` (stable) or `radixsort_msd` (unstable).
   * **Adaptive / Nearly Sorted (`nearly_sorted == true`)**: Inlines `algoat::sorting::timsort(span)`.
   * **Stable Sort (`stable == true`)**: `blocksort` (`in_place`) or `mergesort` (`out_of_place`).
   * **General Unstable Default**: `insertionsort` ($N \le 32$) or `introsort`.
2. **`algoat::meta::static_search(data, target, policy)`** statically routes using `if constexpr`:
   * **`static_btree == true`**: Builds/queries cache-line aligned 64-byte `StaticBTree<T>` with optional software `prefetch`.
   * **`eytzinger == true`**: Builds/queries cache-oblivious breadth-first `EytzingerSearchTree<T>` with optional lookahead `prefetch`.
   * **`galloping == true`**: Inlines `algoat::searching::galloping_search`.
   * **`branchless == true`**: Inlines `algoat::searching::branchless_lower_bound<Policy.prefetch>` emitting hardware `CMOV`/`CSEL` instructions.
   * **Default**: Inlines `algoat::searching::binary_search`.
3. **`algoat::meta::static_select(data, k, policy)`** statically routes using `if constexpr`:
   * **`floyd_rivest == true`**: Inlines `algoat::selection::select_optimal` (Floyd-Rivest Algorithm 489 sampling).
   * **`branchless == true`**: Inlines `algoat::selection::pdqselect` (BlockQuicksort branchless partitioning).
   * **Default (`introselect` / `guaranteed_linear`)**: Inlines `algoat::selection::nth_element` (Musser Introselect with BFPRT fallback).

---

## 4. Domain-Specific Numerics & Hardware Acceleration

Located in [`include/algoat/numerics/`](include/algoat/numerics/) and [`include/algoat/searching/`](include/algoat/searching/).

### 4.1 Float16 Bit-Flip Sort (`float16_sort.hpp`)
Standard floating-point comparisons involve costly floating-point comparison instructions and branch mispredictions. Algoat transforms IEEE-754 16-bit floating-point values into order-preserving unsigned integers:
- **Negative floats** (`u & 0x8000 != 0`): Invert all bits (`~u`).
- **Positive floats** (`u & 0x8000 == 0`): Set sign bit (`u | 0x8000`).

This maps floating point numbers from $- \infty \dots +\infty$ into a strictly monotonic unsigned domain $[0\text{x}0000 \dots 0\text{xFFFF}]$. Large arrays ($\ge 65,536$ elements) are then sorted in a single $O(N)$ counting pass with $65,536$ buckets.

### 4.2 Complex Number Morton Z-Order Sort (`morton.hpp`)
Rather than sorting complex numbers along a single 1D axis (lexicographically by real then imaginary part), Algoat sorts complex numbers along the **2D Morton Z-Order Space-Filling Curve**.
- Interleaves bits of the 32-bit real coordinate with the 32-bit imaginary coordinate into a single 64-bit spatial key.
- Uses x86-64 BMI2 hardware acceleration (`_pdep_u64`) when available.
- Sorts 64-bit Morton keys with an ultra-fast 4-pass 16-bit Radix Sort.
- Preserves 2D spatial locality in cache for spatial indexing and nearest-neighbor applications.

### 4.3 Cache-Oblivious Eytzinger Search Engine (`eytzinger_search_tree.hpp`)
Located in [`include/algoat/searching/eytzinger_search_tree.hpp`](include/algoat/searching/eytzinger_search_tree.hpp).
- Rearranges sorted elements into a 1-indexed breadth-first complete binary search tree layout (Eytzinger array layout).
- Top tree levels reside contiguously in L1 cache lines, eliminating pointer indirection.
- Incorporates deterministic software lookahead prefetching (`__builtin_prefetch` / `_mm_prefetch`) to overlap DRAM memory access latency with branchless index calculations.
- Yields a **2x to 3x query speedup** over `std::lower_bound` for cache-sized datasets.

### 4.4 HyperLogLog++ Cardinality Estimation Sketch (`hyperloglog.hpp`)
Located in [`include/algoat/sketches/`](include/algoat/sketches/).
- Implements Google's HyperLogLog++ algorithm (Heule et al. 2013) with uniform 64-bit hashing, pushing hash collision barriers beyond $10^{18}$ cardinalities.
- **Dual Representation**: Starts in high-precision sparse mode ($p' = 25$, $m' = 2^{25}$ virtual registers) using sorted difference representations, achieving $0.018\%$ relative standard error for small sets, before automatically promoting to dense mode ($P \in [4, 18]$) when memory footprint reaches $6m$ bits.
- **AVX2 Vectorization**: Accelerated harmonic sum calculation using double-precision SIMD bit-shifts (`(1023 - k) << 52`), avoiding single-precision float32 absorption errors across up to 262,144 registers. In-place merge processes dense registers at over 50 GB/s using 4-way unrolled `_mm256_max_epu8`.
- **6-NN Empirical Bias Correction**: Interpolates empirical bias correction tables across $P \in [4, 18]$ in the transition range between Linear Counting and asymptotic Flajolet estimation ($E \le 5m$).
- **Redis Wire Compatibility**: Serializes into Redis-compatible 16-byte `struct hllhdr` headers with dense 6-bit packed registers when $P = 14$ (12,304 bytes total).

### 4.5 Count-Min Sketch with Conservative Update & Space-Saving Heavy Hitters (`count_min.hpp`)
Located in [`include/algoat/sketches/`](include/algoat/sketches/).
- **Count-Min Sketch (`CountMinSketch`)**: Implements Cormode & Muthukrishnan (2005) with Estan & Varghese (2002) Conservative Update (CU). Slashes false positive overestimation error by $50\%\text{--}70\%$ under Zipfian skew while strictly preserving the one-sided non-underestimation invariant ($\hat{f}(x) \ge f(x)$).
- **Column-Interleaved Counter Matrix & Cache Locality**: Counters are laid out in column-interleaved order (`col * depth_ + j`) so that the $d$ row counters $[C[0, \text{col}], C[1, \text{col}], \dots, C[d-1, \text{col}]]$ corresponding to a shared column coordinate reside contiguously in 64-byte cache lines.
- **Fast Independent Hashing & AVX2 Acceleration**: Computes row indices using Dietzfelbinger multiply-shift with precomputed `ROW_M1` and `ROW_M2` tables and Lemire's FastRange (`(hash32 * width) >> 32`), vectorized under AVX2 using `_mm256_mul_epu32` and `_mm256_srli_epi64`. Vectorized horizontal minimum reduction is evaluated in parallel using `_mm256_min_epu32` and `_mm_min_epu32`.
- **Saturating Merge**: Combines sketch instances of identical dimensions with AVX2 saturating 32-bit unsigned arithmetic (`_mm256_add_epi32` clamped against bitwise inverted accumulator).
- **Space-Saving Top-$k$ Engine (`SpaceSavingHeavyHitters` / `SpaceSaving`)**: Constant-space Metwally et al. (2005) `Stream-Summary` engine maintaining a contiguous doubly-linked frequency bucket pool with $O(1)$ fast-path tail insertion and an open-addressed power-of-two flat hash table with cyclic backward-shift deletion. Provides $O(1)$ stream ingestion with zero heap allocations during stream updates, recovering heavy hitters with guaranteed error bounds ($\hat{f}(x) - \text{error}(x) \le f(x) \le \hat{f}(x)$ and $\sum_{i=1}^K \hat{f}_i = N$).

### 4.6 Locality-Sensitive Hashing Suite: $b$-Bit MinHash, Vectorized SimHash, & Banded LSH Index (`lsh.hpp`)
Located in [`include/algoat/sketches/`](include/algoat/sketches/).
- **$b$-Bit Minwise Hashing (`BBitMinHash`)**: Implements Ping Li & Arnd Christian König (WWW 2010 / NeurIPS 2010) compressing standard 64-bit MinHash signatures down to $b \in \{1, 2, 4\}$ bits per hash function. For $K=256, B=2$, the document signature shrinks to exactly 64 bytes (`alignas(64)`), matching a single CPU cache line with a $32\times$ memory reduction. Computes unbiased Jaccard similarity via the closed-form estimator $\hat{J} = \frac{\hat{P}_b - 2^{-b}}{1 - 2^{-b}}$, evaluated at sub-4 ns latency per pair via AVX2 and SWAR bit-parallel population count logic.
- **Vectorized SimHash (`SimHash`)**: Implements Moses S. Charikar (STOC 2002) random hyperplane rounding for angular cosine similarity search. Employs 8 YMM registers (64 float accumulators) with zero stack spills, utilizing an 8 KB L1-cached byte-signs LUT with `_mm256_fmadd_ps` and `_mm256_movemask_ps` to achieve $> 400\text{ million}$ tokens/sec single-core throughput. Provides both 64-bit and 128-bit fingerprints with Charikar cosine distance inversion $\cos(\theta) = \cos(\pi \cdot d_H / f)$ mapped to single-cycle hardware popcount.
- **Banded & Multi-Probe LSH Index (`LSHIndex`)**: Implements Broder (1997), Indyk & Motwani (1998), Rajaraman & Ullman (MMDS Ch. 3), and Lv et al. (VLDB 2007) multi-probe LSH. Structures signatures into $B$ bands of $R$ rows ($K = B \times R$) with SplitMix64 domain-separated band hashing, achieving S-curve candidate amplification $P(s) = 1 - (1 - s^R)^B$. Supports zero-allocation candidate retrieval with flat array deduplication and Radius-1 Hamming perturbation multi-probing.

### 4.7 Compressed FM-Index with Burrows-Wheeler Transform (`fm_index.hpp`)
Located in [`include/algoat/succinct/`](include/algoat/succinct/).
- **Foundational Theory (Ferragina & Manzini 2000, Burrows & Wheeler 1994)**: Compressed self-indexing engine combining the Burrows-Wheeler Transform (BWT) with succinct rank queries for exact full-text pattern matching, occurrence localization, and arbitrary substring decompression.
- **Microarchitectural Core & LF-Mapping**: The core search kernel executes right-to-left backward search using the Last-to-First (LF) mapping:
  $$\mathrm{LF}(i) = C[\mathrm{BWT}[i]] + \mathrm{Occ}(\mathrm{BWT}[i], i)$$
  The character occurrence count table $\mathrm{Occ}(c, i)$ is backed by `algoat::succinct::WaveletMatrix<uint8_t>` with $O(\log \sigma)$ rank queries.
- **Dual Suffix Array Sampling**:
  - **Sampled SA (`sa_samples_` & `sa_sample_marks_`)**: Samples suffix array values at configurable stride $s$ (default $s = 32$) marked in BWT order with `algoat::succinct::RankSelectBitVector`, resolving `locate(P)` within $\mathcal{O}(s)$ LF steps without storing uncompressed 64-bit suffix arrays.
  - **Sampled ISA (`isa_samples_`)**: Text-order inverted suffix array samples at multiples of $s$, enabling `extract(pos, len)` to decompress text directly in $\mathcal{O}(s + len)$ time without retaining raw text.
- **Linear-Time SA-IS Construction (`detail/sais.hpp`)**: Nong, Zhang & Chan (2009) induced sorting algorithm executing in strict $\mathcal{O}(N)$ time and space, parameterized with 64-bit signed indices (`int64_t`) to seamlessly support bioinformatics workloads up to $N = 3 \times 10^9$ bases without integer overflow.
- **Portable Binary Serialization**: Encodes index configuration, alphabet count tables ($C$), BWT wavelet matrix, and sampled arrays into a contiguous binary payload supporting zero-allocation round-trip deserialization.

### 4.8 Lock-Free Circular Ring Buffers (`ring_buffer.hpp`)
Located in [`include/algoat/parallel/ring_buffer.hpp`](include/algoat/parallel/ring_buffer.hpp).
- **Wait-Free SPSC Queue (`SPSCQueue<T, Capacity>`)**: Implements Leslie Lamport's bounded ring buffer (1977) with unmasked monotonic 64-bit indices (`head_`, `tail_`), cache-line-isolated producer/consumer state, and local shadow-index caching (`cached_tail_`, `cached_head_`) to avoid cross-core cache-line reads on the fast path. Uses strict C++20 `memory_order_acquire`/`memory_order_release` pairing (no `seq_cst` fences), explicit `std::construct_at`/`std::destroy_at` lifetime management for non-default-constructible and move-only types, and single-fence `push_bulk`/`pop_bulk` transfers (`std::memcpy` fast path for trivially copyable types).
- **Lock-Free MPMC Queue (`MPMCQueue<T>`)**: Implements Dmitry Vyukov's bounded MPMC queue (2010) using per-cell atomic sequence numbers on cache-line-aligned cells (`alignas(kCacheLineSize)`) allocated once upfront via over-aligned `::operator new`, eliminating both heap allocations in hot paths and cross-core false sharing under high multi-thread contention.

### 4.9 Chase-Lev Dynamic Work-Stealing Deque (`work_stealing_deque.hpp`)
Located in [`include/algoat/parallel/work_stealing_deque.hpp`](include/algoat/parallel/work_stealing_deque.hpp).
- **Weak-Memory Safe Chase-Lev Protocol (Chase & Lev 2005; Lê et al. 2013)**: Provides zero-CAS LIFO `push_bottom`/`pop_bottom` on the owning worker thread and lock-free FIFO `steal_top` across concurrent thief threads, isolating `top_`, `bottom_`, `array_`, and recycled node queues onto separate cache lines (`alignas(kWsdCacheLineSize)`).
- **Compile-Time Dual-Tier Slot Reuse**: Uses inline lock-free `std::atomic<Task>` circular buffers for scalar/pointer handles (`0` steady-state heap allocations) and a slab-backed two-list recycling pool (zero-atomic owner free list + `acq_rel` thief return stack reclaimed in batches via `exchange`) for move-only, non-default-constructible, or over-aligned task objects.
- **Anti-Burnout Thief Backoff (`StealBackoff`, `cpu_relax`)**: Pairs fence-free `empty()` victim probing with bounded exponential hardware `PAUSE`/`YIELD` spin-then-yield backoff so idle thieves do not saturate the coherence bus or starve sibling worker cores.

### 4.10 Blelloch Work-Efficient Parallel Prefix Scan & Stream Compaction (`parallel_scan.hpp`)
Located in [`include/algoat/parallel/parallel_scan.hpp`](include/algoat/parallel/parallel_scan.hpp) and [`src/parallel/parallel_pool.cpp`](src/parallel/parallel_pool.cpp).
- **3-Stage Cache-Tiled Blelloch Engine (`parallel_scan`, `parallel_scan_copy`)**: Combines a read-only parallel tile reduction pass (skipping the last tile to save $N/B$ operations and DRAM traffic), an exact power-of-two Blelloch Up-Sweep/Down-Sweep on the compact tile summary tree (preserving left-to-right associativity `op(ancestor_prefix, left_sum)` for non-commutative monoids such as matrix multiplication and string concatenation), and a parallel local scan pass. Total binary operations are strictly bounded by $\le 2N$, with $3N$ memory traffic.
- **Dormant Work-Stealing Worker Pool (`detail::ParallelWorkerPool`)**: Compiled out-of-line into `libalgoat`, lazily initializes a single persistent set of background OS threads backed by per-worker `WorkStealingDeque<std::size_t>` instances. Workers park on a `std::condition_variable` when idle (`0%` idle CPU usage, zero per-call thread creation) and dynamically steal cache-sized tiles under uneven workloads, while reverse-seeding local deques so LIFO `pop_bottom()` streams tiles in ascending hardware-prefetcher order.
- **Hardware-Aware Cache Tiling & SIMD Fast Paths**: Queries `HardwareTopology::instance().l2_cache_size()` to size tiles dynamically to fit inside L2 cache for any `sizeof(T)`, with AVX2 and ARM NEON vectorized tile reduction and in-register prefix scan kernels for 32-bit and 64-bit integer addition.
- **Parallel Stream Compaction (`parallel_filter`)**: Evaluates the predicate strictly once per element into a compact 1-byte flag buffer, computes exact scatter offsets via the Blelloch exclusive scan over per-tile match counts, and scatters matching elements in parallel while preserving input order (with automatic bucketed fallback for non-default-constructible types).

### 4.11 Product Quantization & Asymmetric Distance Computation (`product_quantizer.hpp`)
Located in [`include/algoat/ann/product_quantizer.hpp`](include/algoat/ann/product_quantizer.hpp).
- **Subspace Decomposition & $32\times$ Compression (`ProductQuantizer`)**: Implements Jégou, Douze, & Schmid (IEEE TPAMI 2011) by partitioning $D$-dimensional float32 vectors into $M$ orthogonal $d$-dimensional subspaces and quantizing each into $K \in [1, 256]$ centroids via Lloyd's $k$-means (`128` floats = `512 B` compressed into `16 B`, or `8 B` = $64\times$ in 4-bit packed Quick-ADC layout).
- **Subspace-Parallel Direct SoA SIMD Training**: Reuses `algoat::parallel::detail::ParallelWorkerPool` to train all $M$ subspaces concurrently with dynamic work-stealing and configurable FAISS-style stratified subsampling (`PQConfig::max_points_per_centroid`), packs subspace slices into contiguous L1/L2-friendly buffers, and evaluates direct squared L2 across 8 centroids per register in AVX2 (`_mm256_sub_ps` + FMA/mul-add + branchless `_mm256_blendv_ps`) or 4 per register in AArch64 NEON (`vfmaq_f32`) over a transposed SoA centroid matrix (avoiding half-norm catastrophic cancellation), paired with scale-aware FAISS-style empty-cluster splitting and early convergence exit.
- **L1-Resident ADC & Packed 4-Bit Quick-ADC (`PrecomputedTable`)**: Stores the $M \times 256$ query distance table with power-of-two stride 256 (`16 KiB` for $M = 16$, resident in L1D cache) and evaluates squared L2 distances with 4-way unrolled accumulators, plus a 32-vector nibble-packed AVX2 `_mm256_shuffle_epi8` (`vpshufb`) Quick-ADC kernel (`pack_codes_quick_adc` / `distance_to_packed_codes_quick_adc`) using a cached per-subspace shifted 8-bit LUT for 4-bit ($K \le 16$) codes.

### 4.12 SMAWK Totally Monotone Matrix Searching & 1D Monge DP (`smawk.hpp`)
Located in [`include/algoat/dp/smawk.hpp`](include/algoat/dp/smawk.hpp).
- **Zero-Extra-Allocation Iterative SMAWK (`algoat::dp::smawk`)**: Computes leftmost row minima of any implicit $N \times M$ totally monotone matrix in strictly $\mathcal{O}(N + M)$ oracle evaluations (Aggarwal, Klawe, Moran, Shor, & Wilber 1987). By skipping level-0 `REDUCE` and exploiting the exact binary floor-halving identity $\sum_{j=1}^{d} \lfloor N/2^j \rfloor + \lfloor N/2^d \rfloor \le N$, all reduced column stacks $R_1 \dots R_d$ reside in prefix `output[0 .. P_d - 1]` while bottom-up level-$d$ answers reside in disjoint suffix `output[N - n_d .. N - 1]`, achieving **zero dynamic heap allocations outside the returned output vector** for all $(N, M)$.
- **Linear-Time Concave 1D DP (`algoat::dp::monge_dp_1d`)**: Implements Galil & Park (1990) over `detail::smawk_into` to solve $\mathrm{dp}[i] = \min_{0 \le j < i} (\mathrm{dp}[j] + \mathrm{cost}(j, i))$ in $\mathcal{O}(N)$ time without $+\infty$ sentinel overflow, using an inline stack buffer for $N \le 2049$ and a single reusable $N/2$ workspace above that threshold.

---

## 5. Adding New Algorithms: Extensible Domain Architecture Guide

Algoat structures its algorithmic portfolio across distinct domains (`"sorting"`, `"searching"`). Rather than using intrusive monolithic dispatch tables or traditional object-oriented virtual inheritance, every domain follows a uniform, decentralized lifecycle built on compile-time C++20 concepts, static polymorphism via closed variants (`std::variant`), and automatic static registry binding.

```mermaid
flowchart TD
    subgraph Specification ["Compile-Time Specification"]
        Concept["C++20 Domain Concepts<br/>(SortAlgorithm / SearchAlgorithm)"]
        Tier1["Tier 1: Ranges Core Algorithm<br/>my_algo(Range, Comp, Proj)"]
        Tier2["Tier 2: Zero-Overhead Adapter Struct<br/>MyAlgo::name(), MyAlgo::sort() / search()"]
        Concept --> Tier1
        Concept --> Tier2
    end

    subgraph Registration ["Decentralized Registration"]
        Macro["Automated Static Self-Registry<br/>ALGOAT_REGISTER_ALGORITHM(Domain, Name, Type)"]
        BaseRegistry["BaseRegistry::global(Domain)<br/>Type-Erased Factory Storage"]
        Tier2 --> Macro
        Macro --> BaseRegistry
    end

    subgraph Dispatch ["Static Polymorphism & Dispatch"]
        Variant["Closed Domain Variant<br/>(SortVariant / SearchVariant)"]
        Dispatcher["Dynamic Dispatcher<br/>Registry&lt;DomainVariant&gt;"]
        Execution["std::visit Dispatch<br/>(with if constexpr Fast-Paths)"]
        Tier2 --> Variant
        Variant --> Dispatcher
        BaseRegistry --> Dispatcher
        Dispatcher --> Execution
    end

    subgraph Verification ["Tripartite Verification Pipeline"]
        UnitTests["Deterministic Unit Tests<br/>(Ranges, Projections, Spans)"]
        PBT["Invariant PBT (RapidCheck)<br/>(Conservation, Monotonicity, Parity)"]
        Fuzzing["Continuous Differential Fuzzing<br/>(libFuzzer vs std Reference)"]
        Tier1 --> UnitTests
        Execution --> PBT
        Execution --> Fuzzing
    end
```

---

### 5.1 Domain Concept Contracts

Every algorithm in Algoat must satisfy the compile-time contract defined in its domain umbrella header:

#### Sorting Domain (`include/algoat/sorting/sorting.hpp`)
```cpp
template <typename Algo, typename T>
concept SortAlgorithm = requires(Algo algo, std::span<T> data) {
    { algo.name() } -> std::convertible_to<std::string_view>;
    { algo.sort(data) } -> std::same_as<void>;
    { algo.preferred_min_size() } -> std::convertible_to<std::size_t>;
};
```

#### Searching Domain (`include/algoat/searching/searching.hpp`)
```cpp
template <typename Algo, typename T>
concept SearchAlgorithm = requires(Algo algo, std::span<T> data, const T& target) {
    { algo.name() } -> std::convertible_to<std::string_view>;
    { algo.search(data, target) } -> std::same_as<std::optional<std::size_t>>;
    { algo.requires_sorted() } -> std::same_as<bool>;
};
```

---

### 5.2 Step-by-Step Implementation Workflow

Adding an algorithm to any domain follows four standardized steps:

#### Step 1: Implement the Header and Adapter
Create the header under `include/algoat/<domain>/my_new_<algo>.hpp`. Expose:
1. **Tier 1 (Direct C++20 Ranges Interface)**: A range-based algorithm constrained with standard concepts (`std::ranges::random_access_range`, `std::sortable`, or `std::indirect_strict_weak_order`), supporting projection forwarding via `::algoat::detail::make_comp_proj`.
2. **Tier 2 (Span Convenience Overloads & Adapter Struct)**: An adapter struct conforming to the domain concept (`SortAlgorithm` or `SearchAlgorithm`).
3. **Automated Static Registration**: Call `ALGOAT_REGISTER_ALGORITHM(Domain, Name, Type)` at file scope to register the constructor with `BaseRegistry::global(Domain)`.

##### Example A: Sorting Domain (`include/algoat/sorting/my_new_sort.hpp`)
```cpp
#pragma once

#include "algoat/core/traits.hpp" // for make_comp_proj
#include <concepts>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>

namespace algoat::sorting {

// Tier 1: C++20 Ranges Free Function with Comparator and Projection
template <std::ranges::random_access_range R,
          typename Comp = std::ranges::less,
          typename Proj = std::identity>
    requires std::sortable<std::ranges::iterator_t<R>, Comp, Proj>
constexpr std::ranges::borrowed_iterator_t<R> my_new_sort(R&& data, Comp comp = {},
                                                            Proj proj = {}) {
    auto comp_proj = ::algoat::detail::make_comp_proj(comp, proj);
    // Algorithm core using comp_proj...
    return std::ranges::next(std::ranges::begin(data), std::ranges::end(data));
}

// Span Overloads
template <typename T, typename Compare>
constexpr void my_new_sort(std::span<T> data, Compare comp) {
    my_new_sort(data, std::move(comp), std::identity{});
}

template <typename T>
constexpr void my_new_sort(std::span<T> data) {
    my_new_sort(data, std::ranges::less{});
}

// Tier 2: Zero-Overhead Adapter Conforming to SortAlgorithm
struct MyNewSort {
    [[nodiscard]] constexpr std::string_view name() const noexcept {
        return "mynewsort";
    }

    [[nodiscard]] constexpr std::size_t preferred_min_size() const noexcept {
        return 0; // Minimum element threshold where algorithm is optimal
    }

    template <typename T>
    void sort(std::span<T> data) const {
        my_new_sort(data);
    }

    template <typename T, typename Compare>
    void sort(std::span<T> data, Compare comp) const {
        my_new_sort(data, std::move(comp));
    }
};

} // namespace algoat::sorting

// Automated Self-Registration
#include "algoat/core/registry.hpp"

ALGOAT_REGISTER_ALGORITHM("sorting", "mynewsort", ::algoat::sorting::MyNewSort)
```

##### Example B: Searching Domain (`include/algoat/searching/my_new_search.hpp`)
```cpp
#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>

namespace algoat::searching {

// Tier 1: C++20 Ranges Free Function
template <std::ranges::random_access_range R, typename T = std::ranges::range_value_t<R>,
          typename Comp = std::ranges::less, typename Proj = std::identity>
    requires std::indirect_strict_weak_order<Comp, const T*,
                                             std::projected<std::ranges::iterator_t<R>, Proj>>
std::optional<std::size_t> my_new_search(R&& data, const T& target, Comp comp = {},
                                         Proj proj = {}) {
    // Algorithm core using comparator and projection...
    return std::nullopt;
}

// Span Overloads
template <typename T>
std::optional<std::size_t> my_new_search(std::span<const T> data, const T& target) {
    return my_new_search(data, target, std::ranges::less{}, std::identity{});
}

// Tier 2: Zero-Overhead Adapter Conforming to SearchAlgorithm
struct MyNewSearch {
    [[nodiscard]] constexpr std::string_view name() const noexcept {
        return "mynewsearch";
    }

    [[nodiscard]] constexpr bool requires_sorted() const noexcept {
        return true; // true if algorithm requires pre-sorted input sequence
    }

    template <typename T>
    std::optional<std::size_t> search(std::span<const T> data, const T& target) const {
        return my_new_search(data, target);
    }
};

} // namespace algoat::searching

// Automated Self-Registration
#include "algoat/core/registry.hpp"

ALGOAT_REGISTER_ALGORITHM("searching", "mynewsearch", ::algoat::searching::MyNewSearch)
```

---

#### Step 2: Register in the Domain Variant

In the domain umbrella header ([`include/algoat/sorting/sorting.hpp`](include/algoat/sorting/sorting.hpp) or [`include/algoat/searching/searching.hpp`](include/algoat/searching/searching.hpp)):
1. `#include "algoat/<domain>/my_new_<algo>.hpp"`
2. Append the adapter type to the domain `std::variant`:

```cpp
// For Sorting:
using SortVariant = std::variant<InsertionSort, QuickSort, ..., MyNewSort>;

// For Searching:
using SearchVariant = std::variant<LinearSearch, BinarySearch, ..., MyNewSearch>;
```

> [!NOTE]
> **Static Polymorphism Rationale**: Algoat avoids dynamic dispatch through virtual method tables. Instead, `Registry<DomainVariant>` maps `std::any` instances from the global registry into the variant via `VariantCaster`. Dispatch executes at runtime using `std::visit`, allowing the compiler to optimize and inline algorithm invocations without pointer indirection or cache pollution.

---

#### Step 3: Dispatcher Integration & Specialization Interception

1. **Dynamic Heuristic Dispatch**: Standard algorithms require **no edits** to [`src/core/dispatcher.cpp`](src/core/dispatcher.cpp). The `Dispatcher` dynamically queries `Registry<DomainVariant>::global(Domain)` using runtime input traits (size, sortedness ratio, element type).
2. **Compile-Time Hardware / Numeric Interception**: For domain-specific hardware or numeric specializations (e.g., `bool` via `sort_boolean`, `std::complex` via `sort_complex_morton`, or cache-oblivious `EytzingerSearchTree`), add an explicit `if constexpr` branch inside `Dispatcher::sort` or `Dispatcher::search`:
   ```cpp
   if constexpr (IsSpecialType<ElementType> && std::is_same_v<Comp, std::ranges::less>) {
       my_specialized_kernel(span_view);
       return std::ranges::next(std::ranges::begin(data), std::ranges::end(data));
   }
   ```

---

#### Step 4: Tripartite Verification Suite

Every algorithm must pass three distinct verification tiers before merging:

1. **Deterministic Unit Tests** ([`tests/sorting/`](tests/sorting/) or [`tests/searching/`](tests/searching/)):
   Validate range projections, span overloads, custom comparators, empty/single-element boundary cases, and adapter struct compliance.

2. **Property-Based Invariant Testing (PBT)**:
   Add the adapter type to the parameterized test suite in [`tests/pbt/test_sorting_invariants.cpp`](tests/pbt/test_sorting_invariants.cpp) or [`tests/pbt/test_searching_invariants.cpp`](tests/pbt/test_searching_invariants.cpp):
   ```cpp
   // Sorting invariants: conservation, monotonic ordering, idempotency
   using ComparativeSortAlgos = ::testing::Types<..., MyNewSort>;
   TYPED_TEST_SUITE(ComparativeSortPBT, ComparativeSortAlgos);

   // Searching invariants: positive match parity, absence guarantee, sorted precondition
   using SearchAlgos = ::testing::Types<..., MyNewSearch>;
   TYPED_TEST_SUITE(SearchingPBT, SearchAlgos);
   ```

3. **Continuous Differential Fuzzing**:
   Add the algorithm to [`tests/fuzzing/diff_sort_fuzzer.cpp`](tests/fuzzing/diff_sort_fuzzer.cpp) or [`tests/fuzzing/diff_search_fuzzer.cpp`](tests/fuzzing/diff_search_fuzzer.cpp) to verify bit-level output parity against `std::sort`, `std::stable_sort`, `std::find`, or `std::lower_bound` over raw mutated byte buffers under LLVM libFuzzer.

---

## 6. Python nanobind Interoperability

Located in [`python/`](python/).

- **Zero-Copy NumPy Views**: NumPy arrays are converted to C-contiguous `nb::ndarray` views and mapped directly to `std::span<T>`, executing pure C++ code without memory allocations.
- **GIL Management**: Python list sorting unboxes elements into C++ wrappers (`PyFloatWrapper`, `PyBigIntWrapper`, `PyStringWrapper`), releases the Python GIL (`nb::gil_scoped_release`), sorts using C++ algorithms, and reconstructs the Python list.
- **Rich Comparisons**: `PyGenericWrapper` uses `PyObject_RichCompareBool` with thread-safe GIL acquisition for arbitrary custom Python objects.

---

## 7. Build, Test, and Benchmark Workflows

### Building the C++ Library & Tests
```bash
# Configure with CMake Presets
cmake --preset debug
cmake --build --preset debug -j$(nproc)

# Run full GoogleTest + RapidCheck suite (494 tests)
ctest --preset debug --output-on-failure

# Memory safety validation via AddressSanitizer and UndefinedBehaviorSanitizer
cmake --preset asan
cmake --build --preset asan -j$(nproc)
ctest --test-dir build/asan --output-on-failure
```

### Building & Testing Python Bindings
```bash
# Rebuild and install editable nanobind C++ extension into active virtual environment
CXX=g++ CC=gcc pip install --no-build-isolation -e .

# Run pytest suite
pytest tests/python/
```

### Running Benchmarks
```bash
# Build release benchmarks
cmake --preset release
cmake --build --preset release -j$(nproc)

# C++ sorting and search benchmarks
./build/release/benchmarks/bench_sorting
./build/release/benchmarks/bench_eytzinger_search

# Python / NumPy speedup benchmarks
python benchmarks/bench_python.py
python examples/python/benchmark.py
```

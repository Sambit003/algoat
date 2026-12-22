# Algoat

Algoat is a high-performance C++20, Python, and Go algorithm library featuring smart fallback and dynamic algorithm dispatch based on dataset traits and runtime configuration. It is designed to provide zero-overhead algorithmic primitives for high-performance computing, data processing, and scientific applications.

---

## Features

- **Comprehensive Sorting Suite (20+ Algorithms)**:
  - **Hybrid & High-Performance**: Intro Sort, Tim Sort, Block Sort.
  - **Divide & Conquer / Comparison**: Quick Sort, Merge Sort, Heap Sort, Insertion Sort, Shell Sort (Ciura gap sequence), Comb Sort, Cycle Sort, Bitonic Sort, Bubble Sort, Selection Sort, Gnome Sort.
  - **Distribution & Non-Comparative**: Radix Sort (LSD / MSD), Counting Sort, Bucket Sort, Pigeonhole Sort, Boolean Sort.
  - **Compile-Time Sorting Networks**: Optimal Batcher odd-even sorting networks for fixed extents ($N \le 16$) with branchless conditional swaps.
- **Searching Suite**: Binary Search, Adaptive Binary Search, Interpolation Search, Hybrid Interpolation Search, Linear Search, and Cache-Oblivious **Eytzinger Search Tree** with software lookahead prefetching.
- **Computational Geometry & Spatial Indexing**:
  - **Linear Bounding Volume Hierarchy (`LBVH`)**: Parallel $O(N)$ BVH construction based on Tero Karras' 2012 algorithm with 3D Morton encoding (BMI2 `_pdep_u64`), 16-bit Radix Sort, 64-byte flat node layout, and AVX2 SIMD-vectorized Kay-Kajiya slab ray intersection.
  - **Cache-Conscious Flat K-d Tree (`KDTree`)**: Complete binary tree (Eytzinger indexing) coordinate storage with zero pointer dereferences and Google Highway SIMD distance acceleration for fast k-NN, radius, and box queries.
- **Zero-Overhead Compile-Time Algorithm Selector**: `algoat::meta::static_sort` selects and inlines optimal kernels at compile time via ISO C++20 structural NTTP policies and declarative tag chains (`p::stable | p::in_place`), completely eliminating vtables, branch tables, and runtime profiling passes.
- **Lock-Free Concurrency Primitives (`algoat::parallel`)**:
  - **Circular Ring Buffers**: Wait-free Lamport `SPSCQueue<T, Capacity>` (with shadow-index caching and single-fence bulk transfers) and lock-free Vyukov `MPMCQueue<T>` with cache-line isolation and zero hot-path allocations.
  - **Work-Stealing Deque (`WorkStealingDeque<Task>`)**: Dynamic Chase-Lev work-stealing deque (Lê et al. 2013 weak-memory semantics) with zero-CAS owner push/pop, compile-time inline atomic and slab-recycled boxed task pools, and hardware `PAUSE`/`YIELD` anti-burnout backoff (`StealBackoff`).
  - **Blelloch Parallel Prefix Scan & Stream Compaction (`parallel_scan`, `parallel_scan_copy`, `parallel_filter`)**: Strictly work-efficient ($\le 2N$ ops) cache-tiled Blelloch prefix scan supporting inclusive/exclusive modes and non-commutative monoids, accelerated by AVX2/NEON integer SIMD kernels and a dormant work-stealing worker pool with L2-aware tiling.
- **Approximate Nearest Neighbor Vector Search (`algoat::ann`)**:
  - **Product Quantization & ADC (`ProductQuantizer`)**: $16\times\text{–}32\times$ float32 vector compression (Jégou et al., IEEE TPAMI 2011; up to $64\times$ with packed 4-bit Quick-ADC) with subspace-parallel direct SoA AVX2/NEON $k$-means training ($< 2\text{ s}$ full / $< 1\text{ s}$ subsampled for $10^5$ 128-D vectors), L1-resident Asymmetric Distance Computation ($> 170\text{M}$ distances/sec/core), and 32-vector nibble-packed AVX2 `vpshufb` Quick-ADC ($> 1.2\text{B}$ distances/sec/core).
- **Dynamic Programming Optimizers (`algoat::dp`)**:
  - **SMAWK & 1D Monge DP (`smawk`, `monge_dp_1d`)**: Iterative in-place SMAWK computing leftmost row minima of implicit $N \times M$ totally monotone matrices in $\mathcal{O}(N + M)$ oracle evaluations with zero heap allocations outside the output vector, plus Galil–Park $\mathcal{O}(N)$ 1D concave/Monge DP.
- **Smart Dynamic Dispatch**: Automatically analyzes data profiles in a single $O(N)$ pass to select the optimal algorithm (e.g., `InsertionSort` for $N < 32$, `TimSort` for partially ordered data, `RadixSortLSD` for large integers, `IntroSort` as default).
- **Runtime JSON Configuration**: Dynamically override algorithms or fallback behavior via JSON configuration (`nlohmann/json`).
- **Python nanobind Integration**: Zero-copy Python bindings with support for native Python lists and direct contiguous NumPy `ndarray` views (`float16`, `float32`, `float64`, `int32`, `int64`, `uint32`, `uint64`, `complex64`, `complex128`, `bool_`).

---

## Domain-Specific Numerics & Hardware Acceleration

Algoat implements specialized, non-comparative sorting backends to bypass the standard $O(N \log N)$ comparison constraints for specific numeric domains, significantly outperforming standard libraries:

- **Boolean Arrays (`bool`)**: Utilizes a branchless counting pass and hardware memory sets for $O(N)$ execution (**~23.9x speedup** vs `numpy.sort`).
- **Float16 (`numpy.float16`)**: Employs an order-preserving bit-flipping technique to maintain strict weak ordering without floating-point comparisons, coupled with a cache-aligned 16-bit Counting Sort (**~2.1x speedup** vs `numpy.sort`).
- **Complex Numbers (`complex64`, `complex128`)**: Replaces 1D lexicographical sorting with 2D spatial locality. Offers three configurable space-filling curve backends:
  - **Morton Z-order (Default)**: Computes 64-bit interleaved keys in $O(N)$ using hardware BMI2 `_pdep_u64` instructions, followed by a tuned 4-pass 16-bit Radix Sort (**~2.1x speedup** vs `numpy.sort`). Maximum throughput.
  - **Hilbert Curve**: Continuous space-filling curve providing maximum cache locality for downstream distance/range queries.
  - **Hybrid Curve**: A two-tier hierarchy balancing Morton's fast key generation with Hilbert's continuous locality.

---

## Installation

### Python (via pip)

Cross-platform binary wheels are available for Python 3.10+:
```bash
pip install algoat
```

For editable local development:
```bash
CXX=g++ CC=gcc pip install --no-build-isolation -e .
```

### C++ (via CMake / Source)

Algoat requires a C++20 compliant compiler (`g++-12+`, `clang-14+`, or MSVC 2022+) and CMake 3.21+:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
sudo cmake --install build
```

### C++ (via Package Managers)

> [!NOTE]
> **Coming Soon**: Official packages on Conan Center and vcpkg registries are currently in preparation for the upcoming major release.

**Conan 2.x:**
```bash
conan install --requires algoat/0.1.1
```

**vcpkg:**
```bash
vcpkg install algoat
```

---

## Usage

### C++ Usage

```cpp
#include <algoat/algoat.hpp>
#include <array>
#include <iostream>
#include <span>
#include <vector>

namespace p = algoat::meta::policy;

int main() {
    std::vector<int> data = {42, 7, 19, 100, 3, 55, 21};

    // 1. Dynamic Dispatch (Runtime data profiling pass)
    algoat::sort(std::span{data});

    // 2. Zero-Overhead Compile-Time Selector (Direct inlining, O(0) dispatch overhead)
    algoat::meta::static_sort(std::span{data}, p::stable | p::in_place);

    // 3. Compile-Time Sorting Networks for Fixed Extents (N <= 16)
    std::array<int, 8> small_buffer = {8, 4, 7, 1, 3, 6, 2, 5};
    algoat::meta::static_sort(std::span<int, 8>{small_buffer});

    // 4. Cache-Oblivious Eytzinger Search Tree with Software Lookahead Prefetching
    algoat::searching::EytzingerSearchTree<int> tree(std::span<const int>{data});
    std::size_t idx = tree.lower_bound(19);
    if (idx < data.size() && data[idx] == 19) {
        std::cout << "Found 19 at index " << idx << "\n";
    }

    return 0;
}
```

### Python Usage

```python
import algoat
import numpy as np

# Smart dispatch — automatically routes to the O(N) Float16 hybrid sort
arr = np.random.rand(1_000_000).astype(np.float16)
sorted_arr = algoat.sort(arr)

# Sort standard Python lists out-of-place or in-place
data = [42, 7, 19, 100, 3, 55, 21]
algoat.sort_inplace(data) # [3, 7, 19, 21, 42, 55, 100]

# Search in sorted data
index = algoat.search(data, 19)
print(index)  # 2
```

### Go Usage (`algoat-go`)

```go
package main

import (
	"fmt"
	"github.com/Sambit003/algoat/go/algoat"
)

func main() {
	// Zero-copy in-place parallel sort (up to 7x-11x faster than slices.Sort on large slices)
	data := []int64{42, 7, 19, 100, 3, 55, 21}
	algoat.Sort(data)
	fmt.Println(data) // [3 7 19 21 42 55 100]

	// Branchless lower-bound search
	idx := algoat.Search(data, int64(19))
	fmt.Println("Found at index:", idx) // 2

	// Zero-copy Top-K selection
	top3 := algoat.TopK(data, 3)
	fmt.Println("Top 3:", top3) // [3 7 19]
}
```

---

## Examples & Benchmarks

For complete, runnable standalone examples and benchmark suites, see:
- **[C++ Examples](examples/cpp/README.md)**: Contains `basic_usage.cpp` and `physics_simulation_2d.cpp`.
- **[Python Examples](examples/python/README.md)**: Contains `basic_usage.py`, `iot_sensor_analysis.py`, and the `benchmark.py` NumPy speedup suite.

---

## Architecture & Contributing

Algoat uses a **Registry and Dispatcher** pattern. Algorithms are registered using a `std::variant` to eliminate virtual table (`vtable`) overhead. The `Dispatcher` dynamically analyzes incoming data using `DataTraits` (size, sortedness ratio, duplicates) and selects an optimal algorithm if one is not explicitly configured via `AlgoConfig`.

- For an in-depth guide on the internal architecture, static dispatch mechanics, and domain numerics, see [ARCHITECTURE.md](ARCHITECTURE.md).
- For local environment setup, build and test workflows, code style guidelines, and contribution recipes, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

Algoat is released under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE).

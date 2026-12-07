/**
 * @file work_stealing_deque.hpp
 * @brief Chase-Lev lock-free dynamic circular work-stealing deque (Le et al. PPoPP 2013).
 *
 * Provides @c algoat::parallel::WorkStealingDeque, a single-owner multi-thief dynamic work-stealing
 * deque optimized for task-parallel runtimes:
 * - Zero-CAS local LIFO @c push_bottom and uncontested @c pop_bottom on the owning worker thread.
 * - Lock-free FIFO @c steal_top across concurrent thief threads with C++20 weak-memory safety.
 * - Compile-time dual-tier storage: inline lock-free @c std::atomic<Task> slots for trivial scalar/
 *   pointer handles (zero steady-state heap allocations) and slab-recycled @c TaskNode slots (owner
 *   free list + lock-free thief return stack) for non-trivial or move-only task types.
 * - Adaptive @c cpu_relax and @c StealBackoff primitives to prevent SMT/thread-pool spin burnout.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace algoat::parallel {

namespace detail {

/// Portable cache-line interference width in bytes (avoids GCC -Winterference-size warnings).
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(__powerpc64__)
inline constexpr std::size_t kWsdCacheLineSize = 128;
#else
inline constexpr std::size_t kWsdCacheLineSize = 64;
#endif

#if defined(__SANITIZE_THREAD__)
#define ALGOAT_WSD_TSAN_ACTIVE 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define ALGOAT_WSD_TSAN_ACTIVE 1
#endif
#endif

/// Uninitialized aligned storage for a single non-trivial Task object.
template <typename T> struct WsdSlotStorage {
    alignas(T) std::byte data[sizeof(T)];

    [[nodiscard]] T* ptr() noexcept {
        return std::launder(reinterpret_cast<T*>(data));
    }

    [[nodiscard]] const T* ptr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(data));
    }
};

/// True when Task can be stored directly inside a lock-free std::atomic<Task> ring slot.
template <typename T, bool IsCandidate = (sizeof(T) <= sizeof(void*)) &&
                                         (alignof(T) <= alignof(void*)) &&
                                         std::is_trivially_copyable_v<T> &&
                                         std::is_copy_constructible_v<T> &&
                                         std::is_copy_assignable_v<T> &&
                                         std::is_move_constructible_v<T> &&
                                         std::is_move_assignable_v<T> &&
                                         std::is_trivially_destructible_v<T> &&
                                         std::is_nothrow_default_constructible_v<T>>
struct InlineAtomicTaskTrait : std::false_type {};

template <typename T>
struct InlineAtomicTaskTrait<T, true>
    : std::bool_constant<std::atomic<T>::is_always_lock_free> {};

template <typename T>
inline constexpr bool kUseInlineAtomicTask = InlineAtomicTaskTrait<T>::value;

struct EmptyPoolState {};

} // namespace detail

/**
 * @brief Emits a hardware spin-wait hint (`PAUSE` on x86, `YIELD` on ARM64) across GCC, Clang,
 * and MSVC while preserving C++20 module BMI portability.
 */
inline void cpu_relax() noexcept {
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#elif defined(_M_ARM64)
    __yield();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

/**
 * @class StealBackoff
 * @brief Bounded exponential hardware-pause-then-yield backoff for work-stealing thief loops.
 *
 * Prevents idle thief threads from saturating the coherence bus with @c seq_cst fences or starving
 * hyperthread sibling worker cores when victim deques are transiently empty.
 */
class StealBackoff {
public:
    static constexpr std::uint32_t kMaxPauseSpins = 64U;

    constexpr StealBackoff() noexcept = default;

    void pause() noexcept {
        if (spins_ <= kMaxPauseSpins) {
            for (std::uint32_t i = 0; i < spins_; ++i) {
                cpu_relax();
            }
            spins_ <<= 1U;
        } else {
            std::this_thread::yield();
        }
    }

    constexpr void reset() noexcept {
        spins_ = 1U;
    }

private:
    std::uint32_t spins_{1U};
};

/**
 * @class WorkStealingDeque
 * @brief Lock-free dynamic circular work-stealing deque (Chase & Lev 2005; Le et al. 2013).
 *
 * @tparam Task Element type representing a schedulable work item. Supports scalar/pointer handles
 *         (stored inline in lock-free atomic slots) as well as move-only, non-default-constructible
 *         or over-aligned task objects (stored in slab-recycled boxed nodes).
 */
template <typename Task> class WorkStealingDeque {
public:
    static_assert(!std::is_reference_v<Task> && !std::is_const_v<Task>,
                  "Task must be a non-const object type");
    static_assert(std::is_nothrow_destructible_v<Task>, "Task must be nothrow destructible");

    static constexpr std::size_t kMaxCapacity =
        std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 2U);

    /**
     * @brief Constructs a dynamic work-stealing deque with the given initial capacity.
     * @param initial_capacity Initial power-of-two slot capacity in [1, 2^62] (default: 64).
     * @throws std::invalid_argument If @p initial_capacity is 0, not a power of two, or > 2^62.
     */
    explicit WorkStealingDeque(std::size_t initial_capacity = 64) {
        if (initial_capacity == 0 || initial_capacity > kMaxCapacity ||
            (initial_capacity & (initial_capacity - 1)) != 0) {
            throw std::invalid_argument(
                "WorkStealingDeque initial_capacity must be a power of 2 in [1, 2^62]");
        }

        auto initial_arr = std::make_unique<CircularArray>(initial_capacity);
        if constexpr (!kInlineTask) {
            pool_.init(initial_capacity);
        }
        array_.store(initial_arr.release(), std::memory_order_relaxed);
    }

    ~WorkStealingDeque() noexcept {
        CircularArray* current = array_.load(std::memory_order_relaxed);
        if (current != nullptr) {
            if constexpr (!kInlineTask) {
                const std::int64_t t = top_.load(std::memory_order_relaxed);
                const std::int64_t b = bottom_.load(std::memory_order_relaxed);
                for (std::int64_t i = t; i < b; ++i) {
                    TaskNode* node = current->get(i);
                    if (node != nullptr) {
                        std::destroy_at(node->storage.ptr());
                    }
                }
            }
            delete current;
        }
    }

    WorkStealingDeque(const WorkStealingDeque&) = delete;
    WorkStealingDeque& operator=(const WorkStealingDeque&) = delete;
    WorkStealingDeque(WorkStealingDeque&&) = delete;
    WorkStealingDeque& operator=(WorkStealingDeque&&) = delete;

    // --- Worker Interface (Only called by the owning thread) ---

    /**
     * @brief Constructs a task in-place at the bottom of the deque (owner thread only).
     * Automatically doubles circular capacity if full. Executes without CAS.
     */
    template <typename... Args> void emplace_bottom(Args&&... args) {
        const std::int64_t b = bottom_.load(std::memory_order_relaxed);
        const std::int64_t t = top_.load(std::memory_order_acquire);
        CircularArray* a = array_.load(std::memory_order_relaxed);

        if (b - t >= static_cast<std::int64_t>(a->capacity())) {
            a = grow_array(a, t, b);
        }

        if constexpr (kInlineTask) {
            Task val(std::forward<Args>(args)...);
            a->put(b, val);
        } else {
            TaskNode* node = pool_.acquire_node(std::forward<Args>(args)...);
            a->put(b, node);
        }

        bottom_.store(b + 1, std::memory_order_release);
    }

    /**
     * @brief Pushes @p task by copy to the bottom of the deque (owner thread only).
     * Automatically resizes if full. Executes without CAS.
     */
    void push_bottom(const Task& task) {
        emplace_bottom(task);
    }

    /**
     * @brief Pushes @p task by move to the bottom of the deque (owner thread only).
     * Automatically resizes if full. Executes without CAS.
     */
    void push_bottom(Task&& task) {
        emplace_bottom(std::move(task));
    }

    /**
     * @brief Pops a task from the bottom of the deque in LIFO order (owner thread only).
     * @return The popped task, or @c std::nullopt if the deque is empty or lost a last-item race.
     */
    [[nodiscard]] std::optional<Task> pop_bottom() {
        const std::int64_t b = bottom_.load(std::memory_order_relaxed) - 1;
        CircularArray* a = array_.load(std::memory_order_relaxed);

#if defined(ALGOAT_WSD_TSAN_ACTIVE)
        bottom_.store(b, std::memory_order_seq_cst);
        std::int64_t t = top_.load(std::memory_order_seq_cst);
#else
        bottom_.store(b, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::int64_t t = top_.load(std::memory_order_relaxed);
#endif

        if (t <= b) {
            SlotValue raw = a->get(b);
            if (t == b) {
                // Exactly one item left: arbitrate against thieves via CAS on top_.
                const bool won = top_.compare_exchange_strong(
                    t, t + 1, std::memory_order_seq_cst, std::memory_order_relaxed);
                bottom_.store(b + 1, std::memory_order_relaxed);
                if (!won) {
                    return std::nullopt;
                }
            }
            if constexpr (kInlineTask) {
                return std::optional<Task>{raw};
            } else {
                return pool_.extract_owner_node(raw);
            }
        }

        // Deque was already empty: restore bottom_ = b + 1.
        bottom_.store(b + 1, std::memory_order_relaxed);
        return std::nullopt;
    }

    // --- Thief Interface (Can be called concurrently by any other thread) ---

    /**
     * @brief Attempts to steal a task from the top of the deque in FIFO order (any thief thread).
     * @return The stolen task, or @c std::nullopt if the deque is empty or lost CAS arbitration.
     */
    [[nodiscard]] std::optional<Task> steal_top() {
#if defined(ALGOAT_WSD_TSAN_ACTIVE)
        std::int64_t t = top_.load(std::memory_order_seq_cst);
        const std::int64_t b = bottom_.load(std::memory_order_seq_cst);
#else
        std::int64_t t = top_.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const std::int64_t b = bottom_.load(std::memory_order_acquire);
#endif

        if (t >= b) {
            return std::nullopt;
        }

        // Must load array_ after bottom_ (acquire) so any resized array is guaranteed visible.
        CircularArray* a = array_.load(std::memory_order_acquire);
        SlotValue raw = a->get(t);

        if (!top_.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst,
                                          std::memory_order_relaxed)) {
            return std::nullopt;
        }

        if constexpr (kInlineTask) {
            return std::optional<Task>{raw};
        } else {
            return pool_.extract_stolen_node(raw);
        }
    }

    /// @brief Returns the approximate number of tasks currently in the deque (fence-free).
    [[nodiscard]] std::size_t size() const noexcept {
        const std::int64_t b = bottom_.load(std::memory_order_acquire);
        const std::int64_t t = top_.load(std::memory_order_acquire);
        return (b > t) ? static_cast<std::size_t>(b - t) : 0U;
    }

    /// @brief Returns true if the deque appears empty (fence-free probe for thief loops).
    [[nodiscard]] bool empty() const noexcept {
        return size() == 0U;
    }

    /// @brief Returns the current capacity of the active circular buffer.
    [[nodiscard]] std::size_t capacity() const noexcept {
        return array_.load(std::memory_order_acquire)->capacity();
    }

private:
    static constexpr bool kInlineTask = detail::kUseInlineAtomicTask<Task>;

    struct TaskNode {
        TaskNode* next{nullptr};
        detail::WsdSlotStorage<Task> storage;
    };

    using SlotValue = std::conditional_t<kInlineTask, Task, TaskNode*>;

    class CircularArray {
    public:
        using AtomicSlot = std::atomic<SlotValue>;
        static constexpr std::size_t kAlign =
            (detail::kWsdCacheLineSize > alignof(AtomicSlot)) ? detail::kWsdCacheLineSize
                                                              : alignof(AtomicSlot);

        explicit CircularArray(std::size_t cap) : capacity_(cap), mask_(cap - 1) {
            if (cap > (~std::size_t{0} / sizeof(AtomicSlot))) {
                throw std::bad_array_new_length();
            }
            const std::size_t bytes = cap * sizeof(AtomicSlot);
            void* raw = ::operator new(bytes, std::align_val_t{kAlign});
            slots_ = static_cast<AtomicSlot*>(raw);
            for (std::size_t i = 0; i < cap; ++i) {
                std::construct_at(&slots_[i], SlotValue{});
            }
        }

        ~CircularArray() noexcept {
            if (slots_ != nullptr) {
                for (std::size_t i = 0; i < capacity_; ++i) {
                    std::destroy_at(&slots_[i]);
                }
                ::operator delete(slots_, std::align_val_t{kAlign});
                slots_ = nullptr;
            }
        }

        CircularArray(const CircularArray&) = delete;
        CircularArray& operator=(const CircularArray&) = delete;
        CircularArray(CircularArray&&) = delete;
        CircularArray& operator=(CircularArray&&) = delete;

        [[nodiscard]] std::size_t capacity() const noexcept {
            return capacity_;
        }

        void put(std::int64_t index, SlotValue val) noexcept {
            const auto pos = static_cast<std::size_t>(index) & mask_;
            if constexpr (kInlineTask) {
                slots_[pos].store(val, std::memory_order_relaxed);
            } else {
                slots_[pos].store(val, std::memory_order_release);
            }
        }

        [[nodiscard]] SlotValue get(std::int64_t index) const noexcept {
            const auto pos = static_cast<std::size_t>(index) & mask_;
            if constexpr (kInlineTask) {
                return slots_[pos].load(std::memory_order_relaxed);
            } else {
                return slots_[pos].load(std::memory_order_acquire);
            }
        }

        [[nodiscard]] std::unique_ptr<CircularArray> grow(std::int64_t top,
                                                          std::int64_t bottom) const {
            if (capacity_ > (kMaxCapacity / 2U)) {
                throw std::bad_array_new_length();
            }
            auto expanded = std::make_unique<CircularArray>(capacity_ * 2U);
            for (std::int64_t i = top; i < bottom; ++i) {
                expanded->put(i, get(i));
            }
            return expanded;
        }

    private:
        std::size_t capacity_{0};
        std::size_t mask_{0};
        AtomicSlot* slots_{nullptr};
    };

    /// Slab-backed recyclable node pool for non-trivial Task types (zero steady-state allocs).
    class BoxedNodePool {
    public:
        static constexpr std::size_t kMaxSlabCount = 4096U;

        BoxedNodePool() noexcept = default;

        void init(std::size_t initial_cap) {
            next_slab_size_ = std::min(initial_cap, kMaxSlabCount);
            allocate_slab(next_slab_size_);
        }

        template <typename... Args> TaskNode* acquire_node(Args&&... args) {
            if (owner_free_list_ == nullptr) {
                // Batch-reclaim all thief-returned nodes in a single atomic exchange.
                owner_free_list_ = returned_nodes_.exchange(nullptr, std::memory_order_acquire);
                if (owner_free_list_ == nullptr) {
                    allocate_slab(next_slab_size_);
                    if (next_slab_size_ < kMaxSlabCount) {
                        next_slab_size_ *= 2U;
                    }
                }
            }

            TaskNode* node = owner_free_list_;
            std::construct_at(reinterpret_cast<Task*>(node->storage.data),
                              std::forward<Args>(args)...);
            owner_free_list_ = node->next;
            node->next = nullptr;
            return node;
        }

        std::optional<Task> extract_owner_node(TaskNode* node) {
            struct RecycleGuard {
                TaskNode* n;
                TaskNode*& free_head;
                ~RecycleGuard() noexcept {
                    std::destroy_at(n->storage.ptr());
                    n->next = free_head;
                    free_head = n;
                }
            } guard{node, owner_free_list_};
            return std::optional<Task>{std::in_place, std::move(*node->storage.ptr())};
        }

        std::optional<Task> extract_stolen_node(TaskNode* node) {
            struct ReturnGuard {
                TaskNode* n;
                std::atomic<TaskNode*>& ret_head;
                ~ReturnGuard() noexcept {
                    std::destroy_at(n->storage.ptr());
                    TaskNode* old_head = ret_head.load(std::memory_order_relaxed);
                    n->next = old_head;
                    while (!ret_head.compare_exchange_weak(old_head, n, std::memory_order_acq_rel,
                                                           std::memory_order_relaxed)) {
                        n->next = old_head;
                    }
                }
            } guard{node, returned_nodes_};
            return std::optional<Task>{std::in_place, std::move(*node->storage.ptr())};
        }

    private:
        struct Slab {
            static constexpr std::size_t kAlign =
                (detail::kWsdCacheLineSize > alignof(TaskNode)) ? detail::kWsdCacheLineSize
                                                                : alignof(TaskNode);
            TaskNode* nodes{nullptr};
            std::size_t count{0};

            explicit Slab(std::size_t n) : count(n) {
                if (n > (~std::size_t{0} / sizeof(TaskNode))) {
                    throw std::bad_array_new_length();
                }
                void* raw = ::operator new(n * sizeof(TaskNode), std::align_val_t{kAlign});
                nodes = static_cast<TaskNode*>(raw);
                for (std::size_t i = 0; i < n; ++i) {
                    std::construct_at(&nodes[i]);
                }
            }

            ~Slab() noexcept {
                if (nodes != nullptr) {
                    for (std::size_t i = 0; i < count; ++i) {
                        std::destroy_at(&nodes[i]);
                    }
                    ::operator delete(nodes, std::align_val_t{kAlign});
                    nodes = nullptr;
                }
            }

            Slab(const Slab&) = delete;
            Slab& operator=(const Slab&) = delete;

            Slab(Slab&& other) noexcept : nodes(other.nodes), count(other.count) {
                other.nodes = nullptr;
                other.count = 0;
            }

            Slab& operator=(Slab&& other) noexcept {
                if (this != &other) {
                    if (nodes != nullptr) {
                        for (std::size_t i = 0; i < count; ++i) {
                            std::destroy_at(&nodes[i]);
                        }
                        ::operator delete(nodes, std::align_val_t{kAlign});
                    }
                    nodes = other.nodes;
                    count = other.count;
                    other.nodes = nullptr;
                    other.count = 0;
                }
                return *this;
            }
        };

        void allocate_slab(std::size_t count) {
            Slab slab(count);
            TaskNode* first = &slab.nodes[0];
            for (std::size_t i = 0; i + 1U < count; ++i) {
                slab.nodes[i].next = &slab.nodes[i + 1U];
            }
            slab.nodes[count - 1U].next = owner_free_list_;
            slabs_.push_back(std::move(slab));
            owner_free_list_ = first;
        }

        alignas(detail::kWsdCacheLineSize) TaskNode* owner_free_list_{nullptr};
        std::size_t next_slab_size_{64U};
        std::vector<Slab> slabs_;
        alignas(detail::kWsdCacheLineSize) std::atomic<TaskNode*> returned_nodes_{nullptr};
    };

    using PoolStorage = std::conditional_t<kInlineTask, detail::EmptyPoolState, BoxedNodePool>;

    CircularArray* grow_array(CircularArray* current, std::int64_t top, std::int64_t bottom) {
        std::unique_ptr<CircularArray> expanded = current->grow(top, bottom);
        retired_arrays_.push_back(nullptr);
        retired_arrays_.back().reset(current);
        CircularArray* raw_expanded = expanded.release();
        array_.store(raw_expanded, std::memory_order_release);
        return raw_expanded;
    }

    alignas(detail::kWsdCacheLineSize) std::atomic<std::int64_t> top_{0};
    alignas(detail::kWsdCacheLineSize) std::atomic<std::int64_t> bottom_{0};
    alignas(detail::kWsdCacheLineSize) std::atomic<CircularArray*> array_{nullptr};

    // Owner-only retirement list keeping old circular buffers valid for concurrent thieves
    std::vector<std::unique_ptr<CircularArray>> retired_arrays_;
    PoolStorage pool_{};
};

#if defined(ALGOAT_WSD_TSAN_ACTIVE)
#undef ALGOAT_WSD_TSAN_ACTIVE
#endif

} // namespace algoat::parallel

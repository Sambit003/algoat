/**
 * @file ring_buffer.hpp
 * @brief Lock-free bounded circular ring buffers for low-latency inter-thread communication.
 *
 * Provides:
 * 1. @c algoat::parallel::SPSCQueue: Wait-free Single-Producer Single-Consumer bounded ring
 *    buffer based on Lamport (1977) with C++20 acquire-release memory ordering, cache-line
 *    isolation, producer/consumer shadow-index caching, and single-fence bulk transfer.
 * 2. @c algoat::parallel::MPMCQueue: Lock-free Multi-Producer Multi-Consumer bounded ring
 *    buffer based on Dmitry Vyukov's (2010) per-cell sequence-tag protocol with cache-line
 *    padded cells and aligned upfront heap allocation.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace algoat::parallel {

namespace detail {

/// Portable cache-line interference width in bytes (avoids GCC -Winterference-size warnings).
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(__powerpc64__)
inline constexpr std::size_t kCacheLineSize = 128;
#else
inline constexpr std::size_t kCacheLineSize = 64;
#endif

/// Uninitialized aligned storage for a single ring-buffer element.
template <typename T> struct SlotStorage {
    alignas(T) std::byte data[sizeof(T)];

    [[nodiscard]] T* ptr() noexcept {
        return std::launder(reinterpret_cast<T*>(data));
    }

    [[nodiscard]] const T* ptr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(data));
    }
};

} // namespace detail

/**
 * @class SPSCQueue
 * @brief Wait-free bounded Single-Producer Single-Consumer (SPSC) circular ring buffer.
 *
 * Uses unmasked monotonic 64-bit write (@c head_) and read (@c tail_) indices masked only when
 * indexing into the power-of-two slot array, allowing all @p Capacity slots to be utilized.
 * Producer and consumer indices live on separate cache lines along with thread-local shadow
 * copies of the peer index to eliminate cross-core cache-line reads on the fast path.
 *
 * @tparam T Element type stored in the ring buffer.
 * @tparam Capacity Compile-time capacity (must be a non-zero power of two).
 */
template <typename T, std::size_t Capacity> class SPSCQueue {
public:
    static_assert(Capacity > 0 && (Capacity & (Capacity - 1)) == 0,
                  "Capacity must be a power of 2");
    static_assert(std::is_nothrow_destructible_v<T>, "T must be nothrow destructible");

    SPSCQueue() noexcept = default;

    ~SPSCQueue() noexcept {
        if constexpr (!std::is_trivially_destructible_v<T>) {
            std::size_t tail = tail_.load(std::memory_order_relaxed);
            const std::size_t head = head_.load(std::memory_order_relaxed);
            while (tail != head) {
                std::destroy_at(storage_[tail & kMask].ptr());
                ++tail;
            }
        }
    }

    SPSCQueue(const SPSCQueue&) = delete;
    SPSCQueue& operator=(const SPSCQueue&) = delete;
    SPSCQueue(SPSCQueue&&) = delete;
    SPSCQueue& operator=(SPSCQueue&&) = delete;

    /**
     * @brief Constructs an element in-place at the back of the queue (producer thread only).
     * @return @c true if the element was enqueued; @c false if the queue is full.
     */
    template <typename... Args>
    bool try_emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head - cached_tail_ == Capacity) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (head - cached_tail_ == Capacity) {
                return false;
            }
        }

        std::construct_at(reinterpret_cast<T*>(storage_[head & kMask].data),
                          std::forward<Args>(args)...);
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    /**
     * @brief Non-blocking copy push (producer thread only).
     * @return @c true on success, @c false if the queue is full.
     */
    bool try_push(const T& item) noexcept(std::is_nothrow_copy_constructible_v<T>) {
        return try_emplace(item);
    }

    /**
     * @brief Non-blocking move push (producer thread only).
     * @return @c true on success, @c false if the queue is full.
     */
    bool try_push(T&& item) noexcept(std::is_nothrow_move_constructible_v<T>) {
        return try_emplace(std::move(item));
    }

    /**
     * @brief Non-blocking pop into @p item (consumer thread only).
     * @return @c true on success, @c false if the queue is empty.
     */
    bool try_pop(T& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == cached_head_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (tail == cached_head_) {
                return false;
            }
        }

        T* slot = storage_[tail & kMask].ptr();
        if constexpr (std::is_nothrow_move_assignable_v<T>) {
            item = std::move(*slot);
            std::destroy_at(slot);
            tail_.store(tail + 1, std::memory_order_release);
        } else {
            struct PopGuard {
                T* ptr;
                std::atomic<std::size_t>& tail_ref;
                std::size_t next_tail;
                ~PopGuard() noexcept {
                    std::destroy_at(ptr);
                    tail_ref.store(next_tail, std::memory_order_release);
                }
            } guard{slot, tail_, tail + 1};
            item = std::move(*slot);
        }
        return true;
    }

    /**
     * @brief Enqueues up to @c items.size() elements with a single release fence (producer only).
     * @param items Contiguous span of input elements to copy into the ring buffer.
     * @return Number of elements actually enqueued.
     */
    std::size_t push_bulk(std::span<const T> items) {
        if (items.empty()) {
            return 0;
        }

        const std::size_t head = head_.load(std::memory_order_relaxed);
        std::size_t available = Capacity - (head - cached_tail_);
        if (available < items.size()) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            available = Capacity - (head - cached_tail_);
            if (available == 0) {
                return 0;
            }
        }

        const std::size_t count = std::min(items.size(), available);
        const std::size_t start_idx = head & kMask;
        const std::size_t first_chunk = std::min(count, Capacity - start_idx);
        const std::size_t second_chunk = count - first_chunk;

        if constexpr (std::is_trivially_copyable_v<T> &&
                      std::is_trivially_copy_constructible_v<T>) {
            static_assert(sizeof(detail::SlotStorage<T>) == sizeof(T));
            std::memcpy(static_cast<void*>(storage_.data() + start_idx), items.data(),
                        first_chunk * sizeof(T));
            if (second_chunk > 0) {
                std::memcpy(static_cast<void*>(storage_.data()), items.data() + first_chunk,
                            second_chunk * sizeof(T));
            }
        } else {
            std::size_t constructed = 0;
            try {
                for (; constructed < first_chunk; ++constructed) {
                    std::construct_at(
                        reinterpret_cast<T*>(storage_[start_idx + constructed].data),
                        items[constructed]);
                }
                for (std::size_t i = 0; i < second_chunk; ++i, ++constructed) {
                    std::construct_at(reinterpret_cast<T*>(storage_[i].data), items[constructed]);
                }
            } catch (...) {
                for (std::size_t i = 0; i < constructed; ++i) {
                    std::destroy_at(storage_[(head + i) & kMask].ptr());
                }
                throw;
            }
        }

        head_.store(head + count, std::memory_order_release);
        return count;
    }

    /**
     * @brief Dequeues up to @c items.size() elements with a single release fence (consumer only).
     * @param items Contiguous output span receiving dequeued elements.
     * @return Number of elements actually dequeued.
     */
    std::size_t pop_bulk(std::span<T> items) {
        if (items.empty()) {
            return 0;
        }

        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        std::size_t available = cached_head_ - tail;
        if (available < items.size()) {
            cached_head_ = head_.load(std::memory_order_acquire);
            available = cached_head_ - tail;
            if (available == 0) {
                return 0;
            }
        }

        const std::size_t count = std::min(items.size(), available);
        const std::size_t start_idx = tail & kMask;
        const std::size_t first_chunk = std::min(count, Capacity - start_idx);
        const std::size_t second_chunk = count - first_chunk;

        if constexpr (std::is_trivially_copyable_v<T> &&
                      std::is_trivially_move_assignable_v<T>) {
            static_assert(sizeof(detail::SlotStorage<T>) == sizeof(T));
            std::memcpy(items.data(), static_cast<const void*>(storage_.data() + start_idx),
                        first_chunk * sizeof(T));
            if (second_chunk > 0) {
                std::memcpy(items.data() + first_chunk, static_cast<const void*>(storage_.data()),
                            second_chunk * sizeof(T));
            }
        } else {
            std::size_t consumed = 0;
            try {
                for (; consumed < first_chunk; ++consumed) {
                    T* slot = storage_[start_idx + consumed].ptr();
                    items[consumed] = std::move(*slot);
                    std::destroy_at(slot);
                }
                for (std::size_t i = 0; i < second_chunk; ++i, ++consumed) {
                    T* slot = storage_[i].ptr();
                    items[consumed] = std::move(*slot);
                    std::destroy_at(slot);
                }
            } catch (...) {
                // Destroy remaining slot that threw during move-assignment and advance tail
                // past all destroyed slots to preserve queue invariants.
                std::destroy_at(storage_[(tail + consumed) & kMask].ptr());
                tail_.store(tail + consumed + 1, std::memory_order_release);
                throw;
            }
        }

        tail_.store(tail + count, std::memory_order_release);
        return count;
    }

    /// @brief Returns true if the queue appears empty at the moment of inspection.
    [[nodiscard]] bool empty() const noexcept {
        return size() == 0;
    }

    /// @brief Returns the approximate number of elements currently stored in the queue.
    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        const std::size_t head = head_.load(std::memory_order_acquire);
        if (head <= tail) {
            return 0;
        }
        const std::size_t diff = head - tail;
        return std::min(diff, Capacity);
    }

    /// @brief Returns the compile-time fixed capacity of the ring buffer.
    [[nodiscard]] constexpr std::size_t capacity() const noexcept {
        return Capacity;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;

    // Producer-owned cache line
    alignas(detail::kCacheLineSize) std::atomic<std::size_t> head_{0};
    std::size_t cached_tail_{0};

    // Consumer-owned cache line
    alignas(detail::kCacheLineSize) std::atomic<std::size_t> tail_{0};
    std::size_t cached_head_{0};

    // Cache-line isolated slot storage (respects over-aligned T per C++20 [dcl.align])
    static constexpr std::size_t kStorageAlign =
        (detail::kCacheLineSize > alignof(T)) ? detail::kCacheLineSize : alignof(T);
    alignas(kStorageAlign) std::array<detail::SlotStorage<T>, Capacity> storage_{};
};

/**
 * @class MPMCQueue
 * @brief Lock-free bounded Multi-Producer Multi-Consumer (MPMC) circular ring buffer.
 *
 * Implements Dmitry Vyukov's bounded MPMC queue (2010) using per-cell atomic sequence
 * numbers and cache-line-aligned cells to eliminate false sharing across concurrent cores.
 * All storage is allocated once upfront with cache-line alignment; zero heap allocations
 * occur on @c try_push or @c try_pop.
 *
 * @tparam T Element type stored in the ring buffer.
 */
template <typename T> class MPMCQueue {
public:
    static_assert(std::is_nothrow_destructible_v<T>, "T must be nothrow destructible");

    /**
     * @brief Constructs a bounded MPMC ring buffer with the given power-of-two capacity.
     * @param capacity Number of slots (must be a power of two >= 2).
     * @throws std::invalid_argument If @p capacity < 2 or is not a power of two.
     */
    explicit MPMCQueue(std::size_t capacity)
        : buffer_mask_(capacity - 1), capacity_(capacity) {
        if (capacity < 2 || (capacity & (capacity - 1)) != 0) {
            throw std::invalid_argument("MPMCQueue capacity must be a power of 2 >= 2");
        }

        if (capacity_ > (~std::size_t{0} / sizeof(Cell))) {
            throw std::bad_array_new_length();
        }
        const std::size_t bytes = capacity_ * sizeof(Cell);
        void* raw = ::operator new(bytes, std::align_val_t{alignof(Cell)});
        buffer_ = static_cast<Cell*>(raw);

        for (std::size_t i = 0; i < capacity_; ++i) {
            std::construct_at(&buffer_[i], i);
        }
    }

    ~MPMCQueue() noexcept {
        if (buffer_ != nullptr) {
            if constexpr (!std::is_trivially_destructible_v<T>) {
                std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
                while (true) {
                    Cell& cell = buffer_[pos & buffer_mask_];
                    const std::size_t seq = cell.sequence.load(std::memory_order_relaxed);
                    const std::ptrdiff_t dif =
                        static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos + 1);
                    if (dif != 0) {
                        break;
                    }
                    std::destroy_at(cell.storage.ptr());
                    ++pos;
                }
            }

            for (std::size_t i = 0; i < capacity_; ++i) {
                std::destroy_at(&buffer_[i]);
            }
            ::operator delete(buffer_, std::align_val_t{alignof(Cell)});
            buffer_ = nullptr;
        }
    }

    MPMCQueue(const MPMCQueue&) = delete;
    MPMCQueue& operator=(const MPMCQueue&) = delete;
    MPMCQueue(MPMCQueue&&) = delete;
    MPMCQueue& operator=(MPMCQueue&&) = delete;

    /**
     * @brief Constructs an element in-place in a lock-free manner.
     * @return @c true on success, @c false if the queue is full.
     */
    template <typename... Args>
    bool try_emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        static_assert(std::is_nothrow_constructible_v<T, Args...> ||
                          std::is_nothrow_move_constructible_v<T>,
                      "MPMCQueue::try_emplace requires T to be nothrow-constructible from Args... "
                      "or nothrow-move-constructible to avoid wedging a claimed slot on throw");
        if constexpr (!std::is_nothrow_constructible_v<T, Args...>) {
            // Fast pre-check so we don't pay for staging construction/allocation when full.
            const std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
            const std::size_t seq =
                buffer_[pos & buffer_mask_].sequence.load(std::memory_order_acquire);
            if (static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos) < 0) {
                return false;
            }
            // Materialize outside the CAS claim so a throwing constructor cannot leave a claimed
            // slot unpublished.
            T staged(std::forward<Args>(args)...);
            return try_emplace_committed(std::move(staged));
        } else {
            return try_emplace_committed(std::forward<Args>(args)...);
        }
    }

    /**
     * @brief Non-blocking copy push.
     * @return @c true on success, @c false if the queue is full.
     */
    bool try_push(const T& item) noexcept(std::is_nothrow_copy_constructible_v<T>) {
        return try_emplace(item);
    }

    /**
     * @brief Non-blocking move push.
     * @return @c true on success, @c false if the queue is full.
     */
    bool try_push(T&& item) noexcept(std::is_nothrow_move_constructible_v<T>) {
        return try_emplace(std::move(item));
    }

    /**
     * @brief Non-blocking pop into @p item.
     * @return @c true on success, @c false if the queue is empty.
     */
    bool try_pop(T& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
        Cell* cell = nullptr;
        std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);

        while (true) {
            cell = &buffer_[pos & buffer_mask_];
            const std::size_t seq = cell->sequence.load(std::memory_order_acquire);
            const std::ptrdiff_t dif =
                static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos + 1);

            if (dif == 0) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed,
                                                       std::memory_order_relaxed)) {
                    break;
                }
            } else if (dif < 0) {
                return false;
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }

        T* slot = cell->storage.ptr();
        if constexpr (std::is_nothrow_move_assignable_v<T>) {
            item = std::move(*slot);
            std::destroy_at(slot);
            cell->sequence.store(pos + buffer_mask_ + 1, std::memory_order_release);
        } else {
            struct PopGuard {
                T* ptr;
                Cell* cell_ptr;
                std::size_t next_seq;
                ~PopGuard() noexcept {
                    std::destroy_at(ptr);
                    cell_ptr->sequence.store(next_seq, std::memory_order_release);
                }
            } guard{slot, cell, pos + buffer_mask_ + 1};
            item = std::move(*slot);
        }
        return true;
    }

    /// @brief Returns true if the queue appears empty at the moment of inspection.
    [[nodiscard]] bool empty() const noexcept {
        return size() == 0;
    }

    /// @brief Returns the approximate number of elements currently stored in the queue.
    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t deq = dequeue_pos_.load(std::memory_order_acquire);
        const std::size_t enq = enqueue_pos_.load(std::memory_order_acquire);
        if (enq <= deq) {
            return 0;
        }
        const std::size_t diff = enq - deq;
        return std::min(diff, capacity_);
    }

    /// @brief Returns the fixed capacity of the ring buffer.
    [[nodiscard]] std::size_t capacity() const noexcept {
        return capacity_;
    }

private:
    static constexpr std::size_t kCellAlign =
        (detail::kCacheLineSize > alignof(T)) ? detail::kCacheLineSize : alignof(T);

    struct alignas(kCellAlign) Cell {
        std::atomic<std::size_t> sequence;
        detail::SlotStorage<T> storage;

        explicit Cell(std::size_t init_seq) noexcept : sequence(init_seq) {}
    };

    template <typename... Args>
    bool try_emplace_committed(Args&&... args) noexcept(
        std::is_nothrow_constructible_v<T, Args...>) {
        Cell* cell = nullptr;
        std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);

        while (true) {
            cell = &buffer_[pos & buffer_mask_];
            const std::size_t seq = cell->sequence.load(std::memory_order_acquire);
            const std::ptrdiff_t dif =
                static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos);

            if (dif == 0) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed,
                                                       std::memory_order_relaxed)) {
                    break;
                }
            } else if (dif < 0) {
                return false;
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }

        std::construct_at(reinterpret_cast<T*>(cell->storage.data), std::forward<Args>(args)...);
        cell->sequence.store(pos + 1, std::memory_order_release);
        return true;
    }

    alignas(detail::kCacheLineSize) std::atomic<std::size_t> enqueue_pos_{0};
    alignas(detail::kCacheLineSize) std::atomic<std::size_t> dequeue_pos_{0};
    alignas(detail::kCacheLineSize) Cell* buffer_{nullptr};
    std::size_t buffer_mask_{0};
    std::size_t capacity_{0};
};

} // namespace algoat::parallel

/**
 * @file parallel_pool.hpp
 * @brief Dormant persistent work-stealing worker pool for Algoat parallel algorithms.
 *
 * Reuses a fixed set of background OS threads and per-worker @c WorkStealingDeque instances across
 * calls (zero per-call thread creation and 0% idle CPU usage via condition-variable parking),
 * balancing uneven workloads dynamically via lock-free LIFO/FIFO tile stealing.
 */

#pragma once

#include "algoat/parallel/work_stealing_deque.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace algoat::parallel::detail {

/**
 * @class ParallelWorkerPool
 * @brief Process-wide dormant work-stealing pool compiled into @c libalgoat.
 *
 * Defined out-of-line in @c src/parallel/parallel_pool.cpp to prevent GCC 14 C++20 module
 * guard-variable linkage issues on inline function-local statics.
 */
class ParallelWorkerPool {
public:
    /// @brief Returns the lazily initialized process-wide worker pool singleton.
    static ParallelWorkerPool& instance();

    ParallelWorkerPool(const ParallelWorkerPool&) = delete;
    ParallelWorkerPool& operator=(const ParallelWorkerPool&) = delete;
    ParallelWorkerPool(ParallelWorkerPool&&) = delete;
    ParallelWorkerPool& operator=(ParallelWorkerPool&&) = delete;

    /// @brief Returns total worker count (background threads + calling thread).
    [[nodiscard]] std::size_t num_workers() const noexcept {
        return num_workers_;
    }

    /**
     * @brief Executes @p fn(tile_index) for all @c tile_index in @c [0, num_tiles) in parallel.
     *
     * Seeds per-worker @c WorkStealingDeque instances in reverse so each worker pops its own tiles
     * in ascending cache-friendly order while idle workers steal tail tiles from busy peers.
     * Any exception thrown by @p fn is captured and rethrown on the calling thread.
     */
    template <typename Fn> void parallel_for_tiles(std::size_t num_tiles, Fn&& fn) {
        if (num_tiles == 0U) {
            return;
        }
        if (num_tiles == 1U || num_workers_ <= 1U || is_pool_worker_thread()) {
            for (std::size_t i = 0; i < num_tiles; ++i) {
                fn(i);
            }
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        auto trampoline = [](void* raw_ctx, std::size_t tile_idx) {
            (*static_cast<FnType*>(raw_ctx))(tile_idx);
        };
        dispatch_tiles(num_tiles, trampoline, static_cast<void*>(&fn));
    }

private:
    ParallelWorkerPool();
    ~ParallelWorkerPool() noexcept;

    static bool is_pool_worker_thread() noexcept;
    void dispatch_tiles(std::size_t num_tiles, void (*trampoline)(void*, std::size_t), void* ctx);
    void worker_loop(std::size_t worker_id);
    void execute_worker(std::size_t worker_id, std::size_t active_workers);
    void record_exception(std::exception_ptr ep) noexcept;

    std::size_t num_workers_{1U};
    std::vector<std::unique_ptr<WorkStealingDeque<std::size_t>>> deques_;
    std::vector<std::thread> bg_threads_;

    std::mutex dispatch_mtx_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::condition_variable done_cv_;

    std::uint64_t generation_{0U};
    bool stop_{false};
    std::size_t active_workers_{0U};
    void (*trampoline_)(void*, std::size_t){nullptr};
    void* ctx_{nullptr};

    std::atomic<std::size_t> remaining_bg_{0U};
    std::atomic<bool> has_exception_{false};
    std::mutex exc_mtx_;
    std::exception_ptr first_exception_{nullptr};
};

} // namespace algoat::parallel::detail

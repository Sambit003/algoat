#include "algoat/parallel/detail/parallel_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>

namespace algoat::parallel::detail {

namespace {
thread_local bool t_in_parallel_pool_worker = false;
} // namespace

ParallelWorkerPool& ParallelWorkerPool::instance() {
    static ParallelWorkerPool pool;
    return pool;
}

bool ParallelWorkerPool::is_pool_worker_thread() noexcept {
    return t_in_parallel_pool_worker;
}

ParallelWorkerPool::ParallelWorkerPool() {
    const unsigned int hw = std::thread::hardware_concurrency();
    num_workers_ = (hw > 0U) ? static_cast<std::size_t>(hw) : 1U;

    deques_.reserve(num_workers_);
    for (std::size_t i = 0; i < num_workers_; ++i) {
        deques_.push_back(std::make_unique<WorkStealingDeque<std::size_t>>(64U));
    }

    if (num_workers_ > 1U) {
        bg_threads_.reserve(num_workers_ - 1U);
        for (std::size_t w = 1U; w < num_workers_; ++w) {
            bg_threads_.emplace_back(&ParallelWorkerPool::worker_loop, this, w);
        }
    }
}

ParallelWorkerPool::~ParallelWorkerPool() noexcept {
    {
        std::lock_guard<std::mutex> lock(wake_mtx_);
        stop_ = true;
        ++generation_;
    }
    wake_cv_.notify_all();

    for (auto& th : bg_threads_) {
        if (th.joinable()) {
            th.join();
        }
    }
}

void ParallelWorkerPool::record_exception(std::exception_ptr ep) noexcept {
    std::lock_guard<std::mutex> lock(exc_mtx_);
    if (!first_exception_) {
        first_exception_ = ep;
        has_exception_.store(true, std::memory_order_release);
    }
}

void ParallelWorkerPool::execute_worker(std::size_t worker_id, std::size_t active_workers) {
    t_in_parallel_pool_worker = true;
    struct ScopeReset {
        ~ScopeReset() noexcept {
            t_in_parallel_pool_worker = false;
        }
    } reset_guard;

    try {
        // 1. Drain own deque first (LIFO pops in ascending tile order for hardware prefetching)
        while (auto tile = deques_[worker_id]->pop_bottom()) {
            if (has_exception_.load(std::memory_order_acquire)) {
                break;
            }
            trampoline_(ctx_, *tile);
        }

        // 2. Steal remaining tail tiles from busy peers until all worker deques are empty
        while (!has_exception_.load(std::memory_order_acquire)) {
            bool stole = false;
            bool saw_non_empty = false;
            for (std::size_t off = 1U; off < active_workers; ++off) {
                const std::size_t victim = (worker_id + off) % active_workers;
                if (!deques_[victim]->empty()) {
                    saw_non_empty = true;
                    if (auto tile = deques_[victim]->steal_top()) {
                        trampoline_(ctx_, *tile);
                        stole = true;
                        break;
                    }
                }
            }
            if (!stole) {
                if (!saw_non_empty) {
                    break;
                }
                cpu_relax();
            }
        }
    } catch (...) {
        record_exception(std::current_exception());
    }
}

void ParallelWorkerPool::worker_loop(std::size_t worker_id) {
    std::uint64_t seen_gen = 0U;
    while (true) {
        std::size_t active = 0U;
        {
            std::unique_lock<std::mutex> lock(wake_mtx_);
            wake_cv_.wait(lock, [&]() { return stop_ || generation_ != seen_gen; });
            if (stop_) {
                return;
            }
            seen_gen = generation_;
            active = active_workers_;
        }

        if (worker_id < active) {
            execute_worker(worker_id, active);
            if (remaining_bg_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
                std::lock_guard<std::mutex> lock(wake_mtx_);
                done_cv_.notify_one();
            }
        }
    }
}

void ParallelWorkerPool::dispatch_tiles(std::size_t num_tiles,
                                        void (*trampoline)(void*, std::size_t), void* ctx) {
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mtx_);

    const std::size_t active = std::min(num_workers_, num_tiles);
    const std::size_t base_per_worker = num_tiles / active;
    const std::size_t remainder = num_tiles % active;

    // Seed each worker's persistent deque in reverse order before waking background threads.
    std::size_t cursor = 0U;
    try {
        for (std::size_t w = 0U; w < active; ++w) {
            const std::size_t count = base_per_worker + ((w < remainder) ? 1U : 0U);
            const std::size_t end = cursor + count;
            for (std::size_t t = end; t > cursor; --t) {
                deques_[w]->push_bottom(t - 1U);
            }
            cursor = end;
        }
    } catch (...) {
        for (std::size_t w = 0U; w < active; ++w) {
            while (deques_[w]->pop_bottom().has_value()) {
            }
        }
        throw;
    }

    has_exception_.store(false, std::memory_order_relaxed);
    first_exception_ = nullptr;

    {
        std::lock_guard<std::mutex> lock(wake_mtx_);
        trampoline_ = trampoline;
        ctx_ = ctx;
        active_workers_ = active;
        remaining_bg_.store(active - 1U, std::memory_order_release);
        ++generation_;
    }
    wake_cv_.notify_all();

    // Calling thread participates as worker 0
    execute_worker(0U, active);

    // Wait for all active background workers to finish
    if (remaining_bg_.load(std::memory_order_acquire) > 0U) {
        std::unique_lock<std::mutex> lock(wake_mtx_);
        done_cv_.wait(lock, [&]() { return remaining_bg_.load(std::memory_order_acquire) == 0U; });
    }

    // Drain any unclaimed tiles if an exception aborted execution early
    if (has_exception_.load(std::memory_order_acquire)) {
        for (std::size_t w = 0U; w < active; ++w) {
            while (deques_[w]->pop_bottom().has_value()) {
            }
        }
        std::exception_ptr to_rethrow = first_exception_;
        first_exception_ = nullptr;
        std::rethrow_exception(to_rethrow);
    }
}

} // namespace algoat::parallel::detail

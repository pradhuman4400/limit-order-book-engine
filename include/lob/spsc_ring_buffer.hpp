#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

namespace lob {

// Wait-free, lock-free Single-Producer Single-Consumer (SPSC) sequence-stamped
// ring buffer designed for low-latency queue-to-engine pipelines.
//
// Design highlights:
//   - Power-of-two capacity (bitwise AND index masking, zero modulo).
//   - Single cache-line slot (sizeof(Slot) == sizeof(T) when T is 64B-aligned) —
//     NO redundant per-slot atomic sequence word because write_idx_ / read_idx_
//     already establish full release/acquire happens-before ordering!
//   - Strict cache-line isolation (alignas(64)) separating producer state,
//     consumer state, and ring slots to eliminate false sharing.
//   - Cached remote head/tail indices (Rigtorp trick) to minimize cross-core
//     cache-line bouncing on steady-state pushes/pops.
//   - Both single-item (try_push / try_pop) and batch (push_batch / pop_batch)
//     wait-free APIs. Batch calls amortize the release store across a burst.
//   - Monotonic 1-based sequence numbers returned directly from producer/consumer
//     counters (zero extra cache line traffic).
template <typename T, size_t Capacity>
class SpscSeqRingBuffer {
public:
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "SpscSeqRingBuffer Capacity must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "SpscSeqRingBuffer requires trivially copyable payloads");

    static constexpr size_t kCapacity = Capacity;
    static constexpr size_t kMask     = Capacity - 1;
    static constexpr size_t kSlotSize = sizeof(T);

    SpscSeqRingBuffer() {
        constexpr size_t kAlign = alignof(T) > 64 ? alignof(T) : 64;
        slots_ = static_cast<T*>(
            ::operator new(Capacity * sizeof(T), std::align_val_t{kAlign}));
    }

    ~SpscSeqRingBuffer() {
        if (slots_ != nullptr) {
            constexpr size_t kAlign = alignof(T) > 64 ? alignof(T) : 64;
            ::operator delete(slots_, Capacity * sizeof(T), std::align_val_t{kAlign});
            slots_ = nullptr;
        }
    }

    SpscSeqRingBuffer(const SpscSeqRingBuffer&) = delete;
    SpscSeqRingBuffer& operator=(const SpscSeqRingBuffer&) = delete;

    // Non-blocking wait-free enqueue. Returns false if full.
    // Optionally outputs the strictly monotonic 1-based sequence number.
    [[nodiscard]] bool try_push(const T& item, uint64_t* assigned_seq = nullptr) noexcept {
        const size_t w = write_idx_.load(std::memory_order_relaxed);
        if (w - cached_read_ >= Capacity) [[unlikely]] {
            cached_read_ = read_idx_.load(std::memory_order_acquire);
            if (w - cached_read_ >= Capacity) {
                return false;
            }
        }

        slots_[w & kMask] = item;
        write_idx_.store(w + 1, std::memory_order_release);
        if (assigned_seq != nullptr) {
            *assigned_seq = static_cast<uint64_t>(w + 1);
        }
        return true;
    }

    // Wait-free batch enqueue: writes up to `count` items and publishes with a
    // single release store. Returns the number of items pushed.
    [[nodiscard]] size_t push_batch(const T* items, size_t count,
                                    uint64_t* first_seq = nullptr) noexcept {
        if (count == 0) [[unlikely]] return 0;
        const size_t w = write_idx_.load(std::memory_order_relaxed);
        size_t avail = Capacity - (w - cached_read_);
        if (avail < count) {
            cached_read_ = read_idx_.load(std::memory_order_acquire);
            avail = Capacity - (w - cached_read_);
            if (avail == 0) return 0;
        }
        const size_t n = (count < avail) ? count : avail;
        for (size_t i = 0; i < n; ++i) {
            slots_[(w + i) & kMask] = items[i];
        }
        write_idx_.store(w + n, std::memory_order_release);
        if (first_seq != nullptr) {
            *first_seq = static_cast<uint64_t>(w + 1);
        }
        return n;
    }

    // Non-blocking wait-free dequeue. Returns false if empty.
    // Optionally outputs the strictly monotonic 1-based sequence number.
    [[nodiscard]] bool try_pop(T& out, uint64_t* out_seq = nullptr) noexcept {
        const size_t r = read_idx_.load(std::memory_order_relaxed);
        if (r == cached_write_) [[unlikely]] {
            cached_write_ = write_idx_.load(std::memory_order_acquire);
            if (r == cached_write_) {
                return false;
            }
        }

        out = slots_[r & kMask];
        read_idx_.store(r + 1, std::memory_order_release);
        if (out_seq != nullptr) {
            *out_seq = static_cast<uint64_t>(r + 1);
        }
        return true;
    }

    // Wait-free batch dequeue: reads up to `max_count` items and releases all
    // slots with a single release store. Returns the number of items popped.
    [[nodiscard]] size_t pop_batch(T* out, size_t max_count,
                                   uint64_t* first_seq = nullptr) noexcept {
        if (max_count == 0) [[unlikely]] return 0;
        const size_t r = read_idx_.load(std::memory_order_relaxed);
        size_t avail = cached_write_ - r;
        if (avail < max_count) {
            cached_write_ = write_idx_.load(std::memory_order_acquire);
            avail = cached_write_ - r;
            if (avail == 0) return 0;
        }
        const size_t n = (max_count < avail) ? max_count : avail;
        for (size_t i = 0; i < n; ++i) {
            out[i] = slots_[(r + i) & kMask];
        }
        read_idx_.store(r + n, std::memory_order_release);
        if (first_seq != nullptr) {
            *first_seq = static_cast<uint64_t>(r + 1);
        }
        return n;
    }

    [[nodiscard]] bool empty() const noexcept {
        return read_idx_.load(std::memory_order_acquire) ==
               write_idx_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t size_approx() const noexcept {
        const size_t w = write_idx_.load(std::memory_order_acquire);
        const size_t r = read_idx_.load(std::memory_order_acquire);
        return w - r;
    }

    [[nodiscard]] static constexpr size_t capacity() noexcept { return Capacity; }

private:
    T* slots_ = nullptr;

    // Producer-owned cache line
    alignas(64) std::atomic<size_t> write_idx_{0};
    size_t cached_read_ = 0;

    // Consumer-owned cache line
    alignas(64) std::atomic<size_t> read_idx_{0};
    size_t cached_write_ = 0;
};

} // namespace lob

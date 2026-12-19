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
//   - Strict cache-line isolation (alignas(64)) separating producer state,
//     consumer state, and the ring slots to eliminate false sharing.
//   - Cached remote head/tail indices so producer/consumer avoid reading the
//     other core's atomic cache line on every operation (classic Rigtorp trick).
//   - Monotonic sequence counter stamped by `try_push_seq` / verified via
//     per-slot acquire/release ordering so consumers can assert zero drops
//     and zero reordering.
template <typename T, size_t Capacity>
class SpscSeqRingBuffer {
public:
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "SpscSeqRingBuffer Capacity must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "SpscSeqRingBuffer requires trivially copyable payloads");

    static constexpr size_t kCapacity = Capacity;
    static constexpr size_t kMask     = Capacity - 1;

    SpscSeqRingBuffer() {
        slots_ = static_cast<Slot*>(
            ::operator new(Capacity * sizeof(Slot), std::align_val_t{64}));
        for (size_t i = 0; i < Capacity; ++i) {
            slots_[i].seq.store(0, std::memory_order_relaxed);
        }
    }

    ~SpscSeqRingBuffer() {
        if (slots_ != nullptr) {
            ::operator delete(slots_, Capacity * sizeof(Slot), std::align_val_t{64});
            slots_ = nullptr;
        }
    }

    SpscSeqRingBuffer(const SpscSeqRingBuffer&) = delete;
    SpscSeqRingBuffer& operator=(const SpscSeqRingBuffer&) = delete;

    // Non-blocking wait-free enqueue. Returns false if full.
    // Assigns strictly increasing 1-based sequence numbers across accepted items.
    [[nodiscard]] bool try_push(const T& item, uint64_t* assigned_seq = nullptr) noexcept {
        const size_t w = write_idx_.load(std::memory_order_relaxed);
        if (w - cached_read_ >= Capacity) [[unlikely]] {
            cached_read_ = read_idx_.load(std::memory_order_acquire);
            if (w - cached_read_ >= Capacity) {
                return false;
            }
        }

        const uint64_t seq = w + 1;
        Slot& slot = slots_[w & kMask];
        slot.data = item;
        slot.seq.store(seq, std::memory_order_release);
        write_idx_.store(w + 1, std::memory_order_release);
        if (assigned_seq != nullptr) {
            *assigned_seq = seq;
        }
        return true;
    }

    // Non-blocking wait-free dequeue. Returns false if empty.
    // Optionally returns the slot's sequence number for gap/order verification.
    [[nodiscard]] bool try_pop(T& out, uint64_t* out_seq = nullptr) noexcept {
        const size_t r = read_idx_.load(std::memory_order_relaxed);
        if (r == cached_write_) [[unlikely]] {
            cached_write_ = write_idx_.load(std::memory_order_acquire);
            if (r == cached_write_) {
                return false;
            }
        }

        Slot& slot = slots_[r & kMask];
        const uint64_t expected_seq = r + 1;
        const uint64_t observed_seq = slot.seq.load(std::memory_order_acquire);
        if (observed_seq != expected_seq) [[unlikely]] {
            return false;
        }

        out = slot.data;
        read_idx_.store(r + 1, std::memory_order_release);
        if (out_seq != nullptr) {
            *out_seq = observed_seq;
        }
        return true;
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
    struct alignas(64) Slot {
        std::atomic<uint64_t> seq{0};
        T                     data{};
    };

    Slot* slots_ = nullptr;

    // Producer-owned cache line
    alignas(64) std::atomic<size_t> write_idx_{0};
    size_t cached_read_ = 0;

    // Consumer-owned cache line
    alignas(64) std::atomic<size_t> read_idx_{0};
    size_t cached_write_ = 0;
};

} // namespace lob

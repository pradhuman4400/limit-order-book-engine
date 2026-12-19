#pragma once

#include "types.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace lob {

// Cache-line-aligned fixed-capacity slab arena with an intrusive free list.
// Uses 32-bit slot indices instead of 64-bit pointers so nodes stay compact
// and all indices remain relocatable across copies/moves.
//
// Zero heap allocations occur after construction.
template <typename T>
class SlabPool {
public:
    static_assert(std::is_trivially_destructible_v<T>,
                  "SlabPool requires trivially destructible types");
    static_assert(sizeof(T) >= sizeof(uint32_t),
                  "SlabPool slot must be at least 4 bytes to hold intrusive free index");

    explicit SlabPool(size_t capacity = 1'048'576)
        : capacity_(capacity) {
        if (capacity_ >= static_cast<size_t>(kNullIdx)) {
            capacity_ = static_cast<size_t>(kNullIdx) - 1;
        }
        // Cache-line aligned allocation for deterministic alignment and NUMA/page touch.
        const size_t bytes = capacity_ * sizeof(Slot);
        raw_ = static_cast<Slot*>(::operator new(bytes, std::align_val_t{64}));
        reset();
    }

    ~SlabPool() {
        if (raw_ != nullptr) {
            ::operator delete(raw_, capacity_ * sizeof(Slot), std::align_val_t{64});
            raw_ = nullptr;
        }
    }

    SlabPool(const SlabPool&) = delete;
    SlabPool& operator=(const SlabPool&) = delete;

    SlabPool(SlabPool&& other) noexcept
        : raw_(std::exchange(other.raw_, nullptr)),
          capacity_(std::exchange(other.capacity_, 0)),
          free_head_(std::exchange(other.free_head_, kNullIdx)),
          allocated_(std::exchange(other.allocated_, 0)) {}

    SlabPool& operator=(SlabPool&& other) noexcept {
        if (this != &other) {
            if (raw_ != nullptr) {
                ::operator delete(raw_, capacity_ * sizeof(Slot), std::align_val_t{64});
            }
            raw_       = std::exchange(other.raw_, nullptr);
            capacity_  = std::exchange(other.capacity_, 0);
            free_head_ = std::exchange(other.free_head_, kNullIdx);
            allocated_ = std::exchange(other.allocated_, 0);
        }
        return *this;
    }

    // Rebuilds the intrusive free list in ascending order so early allocations
    // are physically contiguous in memory (optimal L1/L2 cache locality).
    void reset() noexcept {
        if (capacity_ == 0) {
            free_head_ = kNullIdx;
            allocated_ = 0;
            return;
        }
        for (size_t i = 0; i + 1 < capacity_; ++i) {
            raw_[i].next_free = static_cast<uint32_t>(i + 1);
        }
        raw_[capacity_ - 1].next_free = kNullIdx;
        free_head_ = 0;
        allocated_ = 0;
    }

    // Warm up / pre-fault all backing pages so the hot path never triggers
    // demand-zero page faults from the OS kernel.
    void prefault() noexcept {
        for (size_t i = 0; i < capacity_; ++i) {
            // Volatile write prevents optimizer elision while keeping list links intact.
            volatile uint32_t& link = raw_[i].next_free;
            link = (i + 1 < capacity_) ? static_cast<uint32_t>(i + 1) : kNullIdx;
        }
        free_head_ = (capacity_ > 0) ? 0 : kNullIdx;
        allocated_ = 0;
    }

    [[nodiscard]] uint32_t allocate() noexcept {
        const uint32_t idx = free_head_;
        if (idx == kNullIdx) [[unlikely]] {
            return kNullIdx;
        }
        free_head_ = raw_[idx].next_free;
        ++allocated_;
        return idx;
    }

    void deallocate(uint32_t idx) noexcept {
        assert(idx < capacity_);
        assert(allocated_ > 0);
        raw_[idx].next_free = free_head_;
        free_head_ = idx;
        --allocated_;
    }

    [[nodiscard]] T& operator[](uint32_t idx) noexcept {
        assert(idx < capacity_);
        return raw_[idx].value;
    }

    [[nodiscard]] const T& operator[](uint32_t idx) const noexcept {
        assert(idx < capacity_);
        return raw_[idx].value;
    }

    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_t allocated_count() const noexcept { return allocated_; }
    [[nodiscard]] size_t free_count() const noexcept { return capacity_ - allocated_; }
    [[nodiscard]] bool   empty() const noexcept { return allocated_ == 0; }
    [[nodiscard]] bool   full() const noexcept { return free_head_ == kNullIdx; }

    // O(N) diagnostic used strictly by the invariant checker (off hot path).
    // Verifies free-list has no cycles, valid bounds, and exact length == free_count().
    [[nodiscard]] bool validate_free_list(std::vector<uint8_t>* seen_free = nullptr) const {
        if (seen_free != nullptr) {
            seen_free->assign(capacity_, 0);
        }
        size_t count = 0;
        uint32_t cur = free_head_;
        while (cur != kNullIdx) {
            if (cur >= capacity_) {
                return false;
            }
            if (++count > capacity_) {
                return false;  // Cycle detected
            }
            if (seen_free != nullptr) {
                if ((*seen_free)[cur] != 0) {
                    return false;  // Duplicate free slot
                }
                (*seen_free)[cur] = 1;
            }
            cur = raw_[cur].next_free;
        }
        return (count == free_count()) && (count + allocated_ == capacity_);
    }

private:
    union alignas(alignof(T) > alignof(uint32_t) ? alignof(T) : alignof(uint32_t)) Slot {
        T        value;
        uint32_t next_free;

        Slot() noexcept : next_free(kNullIdx) {}
    };

    Slot*    raw_       = nullptr;
    size_t   capacity_  = 0;
    uint32_t free_head_ = kNullIdx;
    size_t   allocated_ = 0;
};

} // namespace lob

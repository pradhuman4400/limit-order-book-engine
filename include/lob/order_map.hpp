#pragma once

#include "types.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

namespace lob {

// SplitMix64 finalizer: strong avalanche for sequential or clustered OrderIds.
[[nodiscard]] inline uint64_t hash_order_id(OrderId x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

[[nodiscard]] inline size_t next_pow2(size_t n) noexcept {
    if (n <= 1) return 1;
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// Open-addressing flat hash map: OrderId -> uint32_t pool index.
// - Pre-allocated power-of-2 contiguous table (zero heap allocations on hot path).
// - Linear probing with backward-shift deletion (NO tombstones! Probe lengths
//   never degrade even after hundreds of millions of Add/Cancel cycles).
// - Sentinel key kInvalidOrderId (0) denotes empty slot.
class OpenAddressingOrderMap {
public:
    static constexpr double kMaxLoadFactor = 0.65;

    explicit OpenAddressingOrderMap(size_t max_elements = 1'048'576) {
        // Choose smallest power-of-2 capacity keeping worst-case load factor <= kMaxLoadFactor.
        // Sizing tightly halves table footprint so large books stay L2/L3 cache-resident.
        const size_t min_slots = static_cast<size_t>(
            static_cast<double>(max_elements) / kMaxLoadFactor) + 16;
        cap_ = next_pow2(min_slots);
        if (cap_ < 16) cap_ = 16;
        mask_ = cap_ - 1;
        max_size_ = static_cast<size_t>(static_cast<double>(cap_) * kMaxLoadFactor);
        if (max_size_ > max_elements) max_size_ = max_elements;

        slots_ = static_cast<Slot*>(
            ::operator new(cap_ * sizeof(Slot), std::align_val_t{64}));
        clear();
    }

    ~OpenAddressingOrderMap() {
        if (slots_ != nullptr) {
            ::operator delete(slots_, cap_ * sizeof(Slot), std::align_val_t{64});
            slots_ = nullptr;
        }
    }

    OpenAddressingOrderMap(const OpenAddressingOrderMap&) = delete;
    OpenAddressingOrderMap& operator=(const OpenAddressingOrderMap&) = delete;

    OpenAddressingOrderMap(OpenAddressingOrderMap&& other) noexcept
        : slots_(std::exchange(other.slots_, nullptr)),
          cap_(std::exchange(other.cap_, 0)),
          mask_(std::exchange(other.mask_, 0)),
          size_(std::exchange(other.size_, 0)),
          max_size_(std::exchange(other.max_size_, 0)) {}

    OpenAddressingOrderMap& operator=(OpenAddressingOrderMap&& other) noexcept {
        if (this != &other) {
            if (slots_ != nullptr) {
                ::operator delete(slots_, cap_ * sizeof(Slot), std::align_val_t{64});
            }
            slots_    = std::exchange(other.slots_, nullptr);
            cap_      = std::exchange(other.cap_, 0);
            mask_     = std::exchange(other.mask_, 0);
            size_     = std::exchange(other.size_, 0);
            max_size_ = std::exchange(other.max_size_, 0);
        }
        return *this;
    }

    void clear() noexcept {
        std::memset(slots_, 0, cap_ * sizeof(Slot));
        size_ = 0;
    }

    // Returns pool index or kNullIdx if not found.
    [[nodiscard]] uint32_t find(OrderId key) const noexcept {
        if (key == kInvalidOrderId) [[unlikely]] return kNullIdx;
        size_t pos = static_cast<size_t>(hash_order_id(key)) & mask_;
        while (true) {
            const OrderId k = slots_[pos].key;
            if (k == key) [[likely]] {
                return slots_[pos].val;
            }
            if (k == kInvalidOrderId) {
                return kNullIdx;
            }
            pos = (pos + 1) & mask_;
        }
    }

    // Returns true if inserted; false if duplicate key or table full.
    [[nodiscard]] bool insert(OrderId key, uint32_t val) noexcept {
        assert(key != kInvalidOrderId);
        if (size_ >= max_size_) [[unlikely]] return false;
        size_t pos = static_cast<size_t>(hash_order_id(key)) & mask_;
        while (true) {
            const OrderId k = slots_[pos].key;
            if (k == kInvalidOrderId) [[likely]] {
                slots_[pos].key = key;
                slots_[pos].val = val;
                ++size_;
                return true;
            }
            if (k == key) [[unlikely]] {
                return false;
            }
            pos = (pos + 1) & mask_;
        }
    }

    // Removes key using backward-shift deletion (tombstone-free).
    // Returns true if erased, false if not present.
    bool erase(OrderId key) noexcept {
        if (key == kInvalidOrderId) [[unlikely]] return false;
        size_t pos = static_cast<size_t>(hash_order_id(key)) & mask_;
        while (true) {
            const OrderId k = slots_[pos].key;
            if (k == kInvalidOrderId) [[unlikely]] {
                return false;
            }
            if (k == key) [[likely]] {
                break;
            }
            pos = (pos + 1) & mask_;
        }

        // Shift subsequent elements back if their home slot allows moving to `pos`.
        size_t hole = pos;
        size_t cur  = (hole + 1) & mask_;
        while (slots_[cur].key != kInvalidOrderId) {
            const size_t home = static_cast<size_t>(hash_order_id(slots_[cur].key)) & mask_;
            // Cyclic interval check: is `home` outside (hole, cur]?
            const bool should_move =
                (hole < cur) ? (home <= hole || home > cur)
                             : (home <= hole && home > cur);
            if (should_move) {
                slots_[hole] = slots_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask_;
        }
        slots_[hole].key = kInvalidOrderId;
        slots_[hole].val = kNullIdx;
        --size_;
        return true;
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] size_t max_size() const noexcept { return max_size_; }
    [[nodiscard]] bool   empty() const noexcept { return size_ == 0; }

private:
    struct alignas(16) Slot {
        OrderId  key;
        uint32_t val;
        uint32_t pad;
    };
    static_assert(sizeof(Slot) == 16);

    Slot*  slots_    = nullptr;
    size_t cap_      = 0;
    size_t mask_     = 0;
    size_t size_     = 0;
    size_t max_size_ = 0;
};

// Direct-indexed flat array map for dense sequential OrderIds in [1, max_id].
// Achieves single-load O(1) lookup with zero hashing overhead when the exchange
// assigns contiguous integer OrderIds.
class DirectOrderIndex {
public:
    explicit DirectOrderIndex(size_t max_id)
        : cap_(max_id + 1) {
        table_ = static_cast<uint32_t*>(
            ::operator new(cap_ * sizeof(uint32_t), std::align_val_t{64}));
        clear();
    }

    ~DirectOrderIndex() {
        if (table_ != nullptr) {
            ::operator delete(table_, cap_ * sizeof(uint32_t), std::align_val_t{64});
            table_ = nullptr;
        }
    }

    DirectOrderIndex(const DirectOrderIndex&) = delete;
    DirectOrderIndex& operator=(const DirectOrderIndex&) = delete;

    DirectOrderIndex(DirectOrderIndex&& other) noexcept
        : table_(std::exchange(other.table_, nullptr)),
          cap_(std::exchange(other.cap_, 0)),
          size_(std::exchange(other.size_, 0)) {}

    DirectOrderIndex& operator=(DirectOrderIndex&& other) noexcept {
        if (this != &other) {
            if (table_ != nullptr) {
                ::operator delete(table_, cap_ * sizeof(uint32_t), std::align_val_t{64});
            }
            table_ = std::exchange(other.table_, nullptr);
            cap_   = std::exchange(other.cap_, 0);
            size_  = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void clear() noexcept {
        std::memset(table_, 0xFF, cap_ * sizeof(uint32_t));  // Fill with kNullIdx
        size_ = 0;
    }

    [[nodiscard]] uint32_t find(OrderId key) const noexcept {
        if (key == kInvalidOrderId || key >= cap_) [[unlikely]] return kNullIdx;
        return table_[key];
    }

    [[nodiscard]] bool insert(OrderId key, uint32_t val) noexcept {
        if (key == kInvalidOrderId || key >= cap_) [[unlikely]] return false;
        if (table_[key] != kNullIdx) [[unlikely]] return false;
        table_[key] = val;
        ++size_;
        return true;
    }

    bool erase(OrderId key) noexcept {
        if (key == kInvalidOrderId || key >= cap_) [[unlikely]] return false;
        if (table_[key] == kNullIdx) [[unlikely]] return false;
        table_[key] = kNullIdx;
        --size_;
        return true;
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_ > 0 ? cap_ - 1 : 0; }
    [[nodiscard]] size_t max_size() const noexcept { return capacity(); }
    [[nodiscard]] bool   empty() const noexcept { return size_ == 0; }

private:
    uint32_t* table_ = nullptr;
    size_t    cap_   = 0;
    size_t    size_  = 0;
};

} // namespace lob

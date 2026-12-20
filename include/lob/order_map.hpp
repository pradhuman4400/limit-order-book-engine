#pragma once

#include "types.hpp"

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    #include <emmintrin.h>
    #define LOB_HAS_SSE2 1
#else
    #define LOB_HAS_SSE2 0
#endif

namespace lob {

// Fast low-bias 64-bit mixer (~5 cycles vs ~15 cycles for full SplitMix64).
// Strong avalanche in both high bits (H1 / probe start) and low 7 bits (H2 tag)
// for sequential, clustered, and power-of-2-strided OrderIds.
[[nodiscard]] inline uint64_t hash_order_id(OrderId x) noexcept {
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 32);
}

[[nodiscard]] inline size_t next_pow2(size_t n) noexcept {
    if (n <= 1) return 1;
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ---------------------------------------------------------------------------
// Open-addressing flat hash map: OrderId -> uint32_t pool index.
//   - Pre-allocated power-of-2 contiguous table (zero hot-path heap allocs).
//   - Linear probing with backward-shift deletion (tombstone-free).
//   - Sentinel key kInvalidOrderId (0) denotes empty slot.
// ---------------------------------------------------------------------------
class OpenAddressingOrderMap {
public:
    static constexpr double kMaxLoadFactor = 0.65;

    explicit OpenAddressingOrderMap(size_t max_elements = 1'048'576) {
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

        size_t hole = pos;
        size_t cur  = (hole + 1) & mask_;
        while (slots_[cur].key != kInvalidOrderId) {
            const size_t home = static_cast<size_t>(hash_order_id(slots_[cur].key)) & mask_;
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

    void prefetch(OrderId key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        const size_t pos = static_cast<size_t>(hash_order_id(key)) & mask_;
        __builtin_prefetch(&slots_[pos], 0, 3);
#else
        (void)key;
#endif
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] size_t max_size() const noexcept { return max_size_; }
    [[nodiscard]] size_t memory_bytes() const noexcept { return cap_ * sizeof(Slot); }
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

// ---------------------------------------------------------------------------
// SwissTable-style SIMD open-addressing map: OrderId -> uint32_t pool index.
//   - 1-byte control metadata per slot (+ 16 mirrored tail bytes for branchless
//     unaligned SIMD loads across table wrap-around).
//   - SSE2 16-wide H2 fingerprint probing filters 15/16 non-matching slots in
//     one instruction before touching the 16-byte KV slot array.
//   - Higher max load factor (0.78) keeps table footprints tighter inside L2/L3.
//   - Abseil-style `was_never_full` erase resets slots straight to kEmpty
//     whenever no 16-slot full run spans the erased slot, and falls back to
//     zero-allocation in-place tombstone cleanup (`drop_deletes_in_place`) if
//     tombstones ever exhaust growth headroom.
// ---------------------------------------------------------------------------
class SwissOrderMap {
public:
    static constexpr double  kMaxLoadFactor = 0.78;
    static constexpr size_t  kGroupWidth    = 16;
    static constexpr uint8_t kEmpty         = 0x80;  // 1000_0000
    static constexpr uint8_t kDeleted       = 0xFE;  // 1111_1110

    explicit SwissOrderMap(size_t max_elements = 1'048'576) {
        const size_t min_slots = static_cast<size_t>(
            static_cast<double>(max_elements) / kMaxLoadFactor) + kGroupWidth;
        cap_ = next_pow2(min_slots);
        if (cap_ < kGroupWidth * 2) cap_ = kGroupWidth * 2;
        mask_ = cap_ - 1;
        max_size_ = static_cast<size_t>(static_cast<double>(cap_) * kMaxLoadFactor);
        if (max_size_ > max_elements) max_size_ = max_elements;
        // Reserve at least 16 empty sentinel bytes so probe loops always terminate.
        max_occupied_ = (cap_ > kGroupWidth) ? (cap_ - kGroupWidth) : max_size_;
        if (max_size_ > max_occupied_) max_size_ = max_occupied_;

        ctrl_ = static_cast<uint8_t*>(
            ::operator new(cap_ + kGroupWidth, std::align_val_t{64}));
        slots_ = static_cast<Slot*>(
            ::operator new(cap_ * sizeof(Slot), std::align_val_t{64}));
        clear();
    }

    ~SwissOrderMap() {
        if (ctrl_ != nullptr) {
            ::operator delete(ctrl_, cap_ + kGroupWidth, std::align_val_t{64});
            ctrl_ = nullptr;
        }
        if (slots_ != nullptr) {
            ::operator delete(slots_, cap_ * sizeof(Slot), std::align_val_t{64});
            slots_ = nullptr;
        }
    }

    SwissOrderMap(const SwissOrderMap&) = delete;
    SwissOrderMap& operator=(const SwissOrderMap&) = delete;

    SwissOrderMap(SwissOrderMap&& other) noexcept
        : ctrl_(std::exchange(other.ctrl_, nullptr)),
          slots_(std::exchange(other.slots_, nullptr)),
          cap_(std::exchange(other.cap_, 0)),
          mask_(std::exchange(other.mask_, 0)),
          size_(std::exchange(other.size_, 0)),
          tombstones_(std::exchange(other.tombstones_, 0)),
          max_size_(std::exchange(other.max_size_, 0)),
          max_occupied_(std::exchange(other.max_occupied_, 0)) {}

    SwissOrderMap& operator=(SwissOrderMap&& other) noexcept {
        if (this != &other) {
            if (ctrl_ != nullptr) {
                ::operator delete(ctrl_, cap_ + kGroupWidth, std::align_val_t{64});
            }
            if (slots_ != nullptr) {
                ::operator delete(slots_, cap_ * sizeof(Slot), std::align_val_t{64});
            }
            ctrl_         = std::exchange(other.ctrl_, nullptr);
            slots_        = std::exchange(other.slots_, nullptr);
            cap_          = std::exchange(other.cap_, 0);
            mask_         = std::exchange(other.mask_, 0);
            size_         = std::exchange(other.size_, 0);
            tombstones_   = std::exchange(other.tombstones_, 0);
            max_size_     = std::exchange(other.max_size_, 0);
            max_occupied_ = std::exchange(other.max_occupied_, 0);
        }
        return *this;
    }

    void clear() noexcept {
        std::memset(ctrl_, kEmpty, cap_ + kGroupWidth);
        size_       = 0;
        tombstones_ = 0;
    }

    [[nodiscard]] uint32_t find(OrderId key) const noexcept {
        if (key == kInvalidOrderId) [[unlikely]] return kNullIdx;
        const uint64_t h  = hash_order_id(key);
        const uint8_t  h2 = static_cast<uint8_t>(h & 0x7F);
        size_t pos = static_cast<size_t>(h >> 7) & mask_;

        while (true) {
            uint16_t match = match_byte(pos, h2);
            while (match != 0) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(match));
                const size_t idx = (pos + bit) & mask_;
                if (slots_[idx].key == key) [[likely]] {
                    return slots_[idx].val;
                }
                match &= static_cast<uint16_t>(match - 1);
            }
            if (match_empty(pos) != 0) {
                return kNullIdx;
            }
            pos = (pos + kGroupWidth) & mask_;
        }
    }

    [[nodiscard]] bool insert(OrderId key, uint32_t val) noexcept {
        assert(key != kInvalidOrderId);
        if (size_ >= max_size_) [[unlikely]] return false;

        // If tombstones ever starve empty slots, compact in-place (zero heap alloc!).
        if (size_ + tombstones_ >= max_occupied_) [[unlikely]] {
            drop_deletes_in_place();
        }

        const uint64_t h  = hash_order_id(key);
        const uint8_t  h2 = static_cast<uint8_t>(h & 0x7F);
        size_t pos = static_cast<size_t>(h >> 7) & mask_;
        size_t first_deleted = cap_;

        while (true) {
            uint16_t match = match_byte(pos, h2);
            while (match != 0) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(match));
                const size_t idx = (pos + bit) & mask_;
                if (slots_[idx].key == key) [[unlikely]] {
                    return false;
                }
                match &= static_cast<uint16_t>(match - 1);
            }

            if (first_deleted == cap_) {
                const uint16_t del = match_byte(pos, kDeleted);
                if (del != 0) {
                    first_deleted = (pos + static_cast<size_t>(std::countr_zero(del))) & mask_;
                }
            }

            const uint16_t emp = match_empty(pos);
            if (emp != 0) {
                const size_t target = (first_deleted != cap_)
                    ? first_deleted
                    : ((pos + static_cast<size_t>(std::countr_zero(emp))) & mask_);
                if (ctrl_[target] == kDeleted) {
                    --tombstones_;
                }
                set_ctrl(target, h2);
                slots_[target].key = key;
                slots_[target].val = val;
                ++size_;
                return true;
            }
            pos = (pos + kGroupWidth) & mask_;
        }
    }

    bool erase(OrderId key) noexcept {
        if (key == kInvalidOrderId) [[unlikely]] return false;
        const uint64_t h  = hash_order_id(key);
        const uint8_t  h2 = static_cast<uint8_t>(h & 0x7F);
        size_t pos = static_cast<size_t>(h >> 7) & mask_;

        while (true) {
            uint16_t match = match_byte(pos, h2);
            while (match != 0) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(match));
                const size_t idx = (pos + bit) & mask_;
                if (slots_[idx].key == key) [[likely]] {
                    erase_at(idx);
                    return true;
                }
                match &= static_cast<uint16_t>(match - 1);
            }
            if (match_empty(pos) != 0) [[unlikely]] {
                return false;
            }
            pos = (pos + kGroupWidth) & mask_;
        }
    }

    void prefetch(OrderId key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        const uint64_t h = hash_order_id(key);
        const size_t pos = static_cast<size_t>(h >> 7) & mask_;
        __builtin_prefetch(&ctrl_[pos], 0, 3);
        __builtin_prefetch(&slots_[pos], 0, 2);
#else
        (void)key;
#endif
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] size_t max_size() const noexcept { return max_size_; }
    [[nodiscard]] size_t tombstones() const noexcept { return tombstones_; }
    [[nodiscard]] size_t memory_bytes() const noexcept {
        return (cap_ + kGroupWidth) + cap_ * sizeof(Slot);
    }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

private:
    struct alignas(16) Slot {
        OrderId  key;
        uint32_t val;
        uint32_t pad;
    };
    static_assert(sizeof(Slot) == 16);

    void set_ctrl(size_t idx, uint8_t byte) noexcept {
        ctrl_[idx] = byte;
        if (idx < kGroupWidth) {
            ctrl_[cap_ + idx] = byte;
        }
    }

    [[nodiscard]] uint16_t match_byte(size_t pos, uint8_t byte) const noexcept {
#if LOB_HAS_SSE2
        const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_ + pos));
        const __m128i pat = _mm_set1_epi8(static_cast<char>(byte));
        return static_cast<uint16_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, pat)));
#else
        uint16_t mask = 0;
        for (size_t i = 0; i < kGroupWidth; ++i) {
            if (ctrl_[pos + i] == byte) mask |= static_cast<uint16_t>(1U << i);
        }
        return mask;
#endif
    }

    [[nodiscard]] uint16_t match_empty(size_t pos) const noexcept {
        return match_byte(pos, kEmpty);
    }

    // Matches either kEmpty (0x80) or kDeleted (0xFE) — both have MSB = 1, while
    // all full H2 fingerprints are in [0x00, 0x7F] (MSB = 0).
    [[nodiscard]] uint16_t match_empty_or_deleted(size_t pos) const noexcept {
#if LOB_HAS_SSE2
        const __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_ + pos));
        return static_cast<uint16_t>(_mm_movemask_epi8(grp));
#else
        uint16_t mask = 0;
        for (size_t i = 0; i < kGroupWidth; ++i) {
            if ((ctrl_[pos + i] & 0x80) != 0) mask |= static_cast<uint16_t>(1U << i);
        }
        return mask;
#endif
    }

    // Abseil SwissTable `was_never_full` test: if fewer than 16 consecutive
    // non-empty slots span `idx`, no probe could have overflowed across `idx`,
    // so we reset directly to kEmpty without creating a tombstone.
    void erase_at(size_t idx) noexcept {
        const size_t before = (idx - kGroupWidth) & mask_;
        const uint16_t empty_before = match_empty(before);
        const uint16_t empty_after  = match_empty(idx);
        const bool was_never_full =
            (empty_before != 0) && (empty_after != 0) &&
            (static_cast<unsigned>(std::countl_zero(empty_before)) +
             static_cast<unsigned>(std::countr_zero(empty_after)) < kGroupWidth);
        if (was_never_full) [[likely]] {
            set_ctrl(idx, kEmpty);
        } else {
            set_ctrl(idx, kDeleted);
            ++tombstones_;
        }
        --size_;
    }

    // Zero-allocation in-place compaction clearing all kDeleted tombstones.
    // Proof of probe-chain integrity:
    //   Phase 1 marks all old tombstones as kEmpty and all live slots as kDeleted
    //   (meaning "unplaced"). Phase 2 places each unplaced entry into the FIRST
    //   slot in probe order that is either kEmpty or kDeleted (unplaced). Because
    //   no placed entry ever skips across a kEmpty or kDeleted slot, turning a
    //   picked-up slot to kEmpty (Case 1) or keeping it kDeleted (Case 2) can
    //   never break any previously placed entry's probe chain.
    void drop_deletes_in_place() noexcept {
        for (size_t i = 0; i < cap_; ++i) {
            if (ctrl_[i] == kDeleted) {
                ctrl_[i] = kEmpty;
            } else if ((ctrl_[i] & 0x80) == 0) {
                ctrl_[i] = kDeleted;
            }
        }
        std::memcpy(ctrl_ + cap_, ctrl_, kGroupWidth);

        for (size_t i = 0; i < cap_; ++i) {
            while (ctrl_[i] == kDeleted) {
                const OrderId key = slots_[i].key;
                const uint64_t h  = hash_order_id(key);
                const uint8_t  h2 = static_cast<uint8_t>(h & 0x7F);
                size_t pos = static_cast<size_t>(h >> 7) & mask_;

                while (true) {
                    const uint16_t avail = match_empty_or_deleted(pos);
                    if (avail != 0) {
                        const size_t dst =
                            (pos + static_cast<size_t>(std::countr_zero(avail))) & mask_;
                        if (dst == i) {
                            set_ctrl(i, h2);
                        } else if (ctrl_[dst] == kEmpty) {
                            slots_[dst] = slots_[i];
                            set_ctrl(dst, h2);
                            set_ctrl(i, kEmpty);
                        } else {
                            std::swap(slots_[dst], slots_[i]);
                            set_ctrl(dst, h2);
                            // ctrl_[i] stays kDeleted; inner while immediately re-homes it.
                        }
                        break;
                    }
                    pos = (pos + kGroupWidth) & mask_;
                }
            }
        }
        tombstones_ = 0;
    }

    uint8_t* ctrl_         = nullptr;
    Slot*    slots_        = nullptr;
    size_t   cap_          = 0;
    size_t   mask_         = 0;
    size_t   size_         = 0;
    size_t   tombstones_   = 0;
    size_t   max_size_     = 0;
    size_t   max_occupied_ = 0;
};

// ---------------------------------------------------------------------------
// Direct-indexed flat array map for dense sequential OrderIds in [1, max_id].
// Single-load O(1) lookup with zero hashing overhead.
// ---------------------------------------------------------------------------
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
        std::memset(table_, 0xFF, cap_ * sizeof(uint32_t));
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

    void prefetch(OrderId key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (key < cap_) {
            __builtin_prefetch(&table_[key], 0, 3);
        }
#else
        (void)key;
#endif
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_ > 0 ? cap_ - 1 : 0; }
    [[nodiscard]] size_t max_size() const noexcept { return capacity(); }
    [[nodiscard]] size_t memory_bytes() const noexcept { return cap_ * sizeof(uint32_t); }
    [[nodiscard]] bool   empty() const noexcept { return size_ == 0; }

private:
    uint32_t* table_ = nullptr;
    size_t    cap_   = 0;
    size_t    size_  = 0;
};

} // namespace lob

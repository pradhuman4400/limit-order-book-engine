#pragma once

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lob {

// Three-level 64-bit hierarchical occupancy bitset.
// Supports up to 64 * 64 * 64 = 262,144 ticks (default 65,536 = 16 * 64 * 64).
//
// Memory footprint for 65,536 ticks:
//   L0: 1 word  (8 B)
//   L1: 16 words (128 B)
//   L2: 1,024 words (8 KB) — fits comfortably inside L1 data cache!
//
// All operations (set, clear, find_prev_set, find_next_set, max_set, min_set)
// execute in strictly O(1) time with at most 3 bit-scan instructions (tzcnt/lzcnt),
// eliminating linear scans over sparse/empty price ticks when a level empties.
template <size_t NumTicks = 65536>
class HierarchicalBitset {
public:
    static_assert(NumTicks > 0 && (NumTicks % 64) == 0,
                  "NumTicks must be a positive multiple of 64");
    static_assert(NumTicks <= 64ULL * 64ULL * 64ULL,
                  "HierarchicalBitset supports at most 262,144 ticks");

    static constexpr size_t kL2Words = NumTicks / 64;
    static constexpr size_t kL1Words = (kL2Words + 63) / 64;
    static constexpr size_t kNotFound = NumTicks;

    HierarchicalBitset() noexcept { clear(); }

    void clear() noexcept {
        l0_ = 0;
        std::memset(l1_, 0, sizeof(l1_));
        std::memset(l2_, 0, sizeof(l2_));
    }

    void set(size_t idx) noexcept {
        assert(idx < NumTicks);
        const size_t w2 = idx >> 6;
        const size_t b2 = idx & 63;
        const uint64_t prev_l2 = l2_[w2];
        l2_[w2] = prev_l2 | (1ULL << b2);
        if (prev_l2 == 0) {
            const size_t w1 = w2 >> 6;
            const size_t b1 = w2 & 63;
            const uint64_t prev_l1 = l1_[w1];
            l1_[w1] = prev_l1 | (1ULL << b1);
            if (prev_l1 == 0) {
                l0_ |= (1ULL << w1);
            }
        }
    }

    void reset(size_t idx) noexcept {
        assert(idx < NumTicks);
        const size_t w2 = idx >> 6;
        const size_t b2 = idx & 63;
        const uint64_t next_l2 = l2_[w2] & ~(1ULL << b2);
        l2_[w2] = next_l2;
        if (next_l2 == 0) {
            const size_t w1 = w2 >> 6;
            const size_t b1 = w2 & 63;
            const uint64_t next_l1 = l1_[w1] & ~(1ULL << b1);
            l1_[w1] = next_l1;
            if (next_l1 == 0) {
                l0_ &= ~(1ULL << w1);
            }
        }
    }

    [[nodiscard]] bool test(size_t idx) const noexcept {
        assert(idx < NumTicks);
        return (l2_[idx >> 6] & (1ULL << (idx & 63))) != 0;
    }

    [[nodiscard]] bool empty() const noexcept { return l0_ == 0; }

    // Highest set bit index in [0, NumTicks), or kNotFound if empty.
    [[nodiscard]] size_t find_max() const noexcept {
        if (l0_ == 0) return kNotFound;
        const size_t w1 = 63 - static_cast<size_t>(std::countl_zero(l0_));
        const size_t b1 = 63 - static_cast<size_t>(std::countl_zero(l1_[w1]));
        const size_t w2 = (w1 << 6) | b1;
        const size_t b2 = 63 - static_cast<size_t>(std::countl_zero(l2_[w2]));
        return (w2 << 6) | b2;
    }

    // Lowest set bit index in [0, NumTicks), or kNotFound if empty.
    [[nodiscard]] size_t find_min() const noexcept {
        if (l0_ == 0) return kNotFound;
        const size_t w1 = static_cast<size_t>(std::countr_zero(l0_));
        const size_t b1 = static_cast<size_t>(std::countr_zero(l1_[w1]));
        const size_t w2 = (w1 << 6) | b1;
        const size_t b2 = static_cast<size_t>(std::countr_zero(l2_[w2]));
        return (w2 << 6) | b2;
    }

    // Highest set bit strictly below `idx`, or kNotFound if none exists.
    [[nodiscard]] size_t find_prev_below(size_t idx) const noexcept {
        if (idx == 0 || l0_ == 0) return kNotFound;
        const size_t pos = idx - 1;
        const size_t w2 = pos >> 6;
        const size_t b2 = pos & 63;

        // Check bits [0..b2] in current L2 word.
        const uint64_t mask2 = (b2 == 63) ? ~0ULL : ((1ULL << (b2 + 1)) - 1ULL);
        const uint64_t v2 = l2_[w2] & mask2;
        if (v2 != 0) {
            return (w2 << 6) | (63 - static_cast<size_t>(std::countl_zero(v2)));
        }

        // Check strictly lower L2 words inside current L1 word.
        const size_t w1 = w2 >> 6;
        const size_t b1 = w2 & 63;
        const uint64_t mask1 = (1ULL << b1) - 1ULL;
        const uint64_t v1 = l1_[w1] & mask1;
        if (v1 != 0) {
            const size_t nb1 = 63 - static_cast<size_t>(std::countl_zero(v1));
            const size_t nw2 = (w1 << 6) | nb1;
            return (nw2 << 6) | (63 - static_cast<size_t>(std::countl_zero(l2_[nw2])));
        }

        // Check strictly lower L1 words in L0.
        const uint64_t mask0 = (1ULL << w1) - 1ULL;
        const uint64_t v0 = l0_ & mask0;
        if (v0 == 0) return kNotFound;
        const size_t nw1 = 63 - static_cast<size_t>(std::countl_zero(v0));
        const size_t nb1 = 63 - static_cast<size_t>(std::countl_zero(l1_[nw1]));
        const size_t nw2 = (nw1 << 6) | nb1;
        return (nw2 << 6) | (63 - static_cast<size_t>(std::countl_zero(l2_[nw2])));
    }

    // Lowest set bit strictly above `idx`, or kNotFound if none exists.
    [[nodiscard]] size_t find_next_above(size_t idx) const noexcept {
        if (idx + 1 >= NumTicks || l0_ == 0) return kNotFound;
        const size_t pos = idx + 1;
        const size_t w2 = pos >> 6;
        const size_t b2 = pos & 63;

        // Check bits [b2..63] in current L2 word.
        const uint64_t mask2 = ~0ULL << b2;
        const uint64_t v2 = l2_[w2] & mask2;
        if (v2 != 0) {
            return (w2 << 6) | static_cast<size_t>(std::countr_zero(v2));
        }

        // Check strictly higher L2 words inside current L1 word.
        const size_t w1 = w2 >> 6;
        const size_t b1 = w2 & 63;
        if (b1 < 63) {
            const uint64_t mask1 = ~0ULL << (b1 + 1);
            const uint64_t v1 = l1_[w1] & mask1;
            if (v1 != 0) {
                const size_t nb1 = static_cast<size_t>(std::countr_zero(v1));
                const size_t nw2 = (w1 << 6) | nb1;
                return (nw2 << 6) | static_cast<size_t>(std::countr_zero(l2_[nw2]));
            }
        }

        // Check strictly higher L1 words in L0.
        if (w1 >= 63) return kNotFound;
        const uint64_t mask0 = ~0ULL << (w1 + 1);
        const uint64_t v0 = l0_ & mask0;
        if (v0 == 0) return kNotFound;
        const size_t nw1 = static_cast<size_t>(std::countr_zero(v0));
        const size_t nb1 = static_cast<size_t>(std::countr_zero(l1_[nw1]));
        const size_t nw2 = (nw1 << 6) | nb1;
        return (nw2 << 6) | static_cast<size_t>(std::countr_zero(l2_[nw2]));
    }

    // Verifies all summary bits match leaf words exactly (invariant checker).
    [[nodiscard]] bool validate_summary() const noexcept {
        uint64_t expected_l0 = 0;
        for (size_t w1 = 0; w1 < kL1Words; ++w1) {
            uint64_t expected_l1 = 0;
            const size_t base = w1 << 6;
            for (size_t b1 = 0; b1 < 64 && (base + b1) < kL2Words; ++b1) {
                if (l2_[base + b1] != 0) {
                    expected_l1 |= (1ULL << b1);
                }
            }
            if (l1_[w1] != expected_l1) return false;
            if (expected_l1 != 0) expected_l0 |= (1ULL << w1);
        }
        return l0_ == expected_l0;
    }

private:
    alignas(64) uint64_t l0_ = 0;
    alignas(64) uint64_t l1_[kL1Words]{};
    alignas(64) uint64_t l2_[kL2Words]{};
};

} // namespace lob

#pragma once

#include "invariants.hpp"
#include "order_map.hpp"
#include "slab_pool.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lob {

// Tier 2 Optimized Engine:
//   - Pre-allocated SlabPool<OrderNode> (32-byte nodes = 2 per cache line!)
//   - Pre-allocated SlabPool<PriceLevel> (intrusive doubly-linked FIFO queues)
//   - OpenAddressingOrderMap (or DirectOrderIndex) with zero heap allocations
//   - Contiguous pre-allocated sorted vector of active price levels per side:
//       * Bids sorted ascending -> back() is best (highest) bid (O(1) push/pop!)
//       * Asks sorted descending -> back() is best (lowest) ask (O(1) push/pop!)
//   - Works for arbitrary unbounded int64_t prices (no fixed tick window needed).
//   - ZERO heap allocations on the hot path after construction.
template <typename OrderMapT = OpenAddressingOrderMap>
class PoolCompactOrderBook {
public:
    static constexpr const char* kName = "PoolCompactOrderBook (pool+intrusive+sorted_vec)";

    explicit PoolCompactOrderBook(size_t max_orders = 1'048'576,
                                  size_t max_levels_per_side = 65'536)
        : order_pool_(max_orders),
          level_pool_(max_levels_per_side * 2),
          order_map_(max_orders),
          max_levels_per_side_(max_levels_per_side) {
        bids_.reserve(max_levels_per_side_);
        asks_.reserve(max_levels_per_side_);
    }

    // Pre-fault all backing memory pages prior to latency-critical benchmarking.
    void prefault() noexcept {
        order_pool_.prefault();
        level_pool_.prefault();
        order_map_.clear();
        bids_.clear();
        asks_.clear();
        bid_total_qty_ = 0;
        ask_total_qty_ = 0;
    }

    void clear() noexcept {
        order_pool_.reset();
        level_pool_.reset();
        order_map_.clear();
        bids_.clear();
        asks_.clear();
        bid_total_qty_ = 0;
        ask_total_qty_ = 0;
    }

    template <typename Sink = NullSink>
    void process(const OrderCommand& cmd, Sink&& sink = Sink{}) noexcept {
        switch (cmd.cmd_type) {
            case CmdType::Add:    add_order(cmd, sink);    break;
            case CmdType::Cancel: cancel_order(cmd, sink); break;
            case CmdType::Modify: modify_order(cmd, sink); break;
            default:
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, cmd.side,
                                RejectReason::InvalidCommand, 0});
                break;
        }
    }

    [[nodiscard]] TopOfBook top_of_book() const noexcept {
        TopOfBook tob;
        if (!bids_.empty()) {
            const LevelEntry& best = bids_.back();
            tob.has_bid  = true;
            tob.best_bid = best.price;
            tob.bid_qty  = level_pool_[best.level_idx].total_qty;
        }
        if (!asks_.empty()) {
            const LevelEntry& best = asks_.back();
            tob.has_ask  = true;
            tob.best_ask = best.price;
            tob.ask_qty  = level_pool_[best.level_idx].total_qty;
        }
        return tob;
    }

    [[nodiscard]] size_t   active_orders() const noexcept { return order_map_.size(); }
    [[nodiscard]] size_t   bid_level_count() const noexcept { return bids_.size(); }
    [[nodiscard]] size_t   ask_level_count() const noexcept { return asks_.size(); }
    [[nodiscard]] TotalQty bid_total_qty() const noexcept { return bid_total_qty_; }
    [[nodiscard]] TotalQty ask_total_qty() const noexcept { return ask_total_qty_; }
    [[nodiscard]] size_t   order_pool_allocated() const noexcept { return order_pool_.allocated_count(); }
    [[nodiscard]] size_t   level_pool_allocated() const noexcept { return level_pool_.allocated_count(); }

    [[nodiscard]] BookSnapshot snapshot() const {
        BookSnapshot snap;
        snap.bid_total_qty = bid_total_qty_;
        snap.ask_total_qty = ask_total_qty_;
        snap.total_orders  = order_map_.size();

        snap.bids.reserve(bids_.size());
        for (size_t i = bids_.size(); i > 0; --i) {
            const LevelEntry& e = bids_[i - 1];
            const PriceLevel& lvl = level_pool_[e.level_idx];
            LevelSnapshot ls;
            ls.price     = e.price;
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.order_count);
            for (uint32_t cur = lvl.head; cur != kNullIdx; cur = order_pool_[cur].next) {
                const OrderNode& o = order_pool_[cur];
                ls.orders.push_back(OrderSnapshot{o.id, e.price, o.qty, o.side});
            }
            snap.bids.push_back(std::move(ls));
        }

        snap.asks.reserve(asks_.size());
        for (size_t i = asks_.size(); i > 0; --i) {
            const LevelEntry& e = asks_[i - 1];
            const PriceLevel& lvl = level_pool_[e.level_idx];
            LevelSnapshot ls;
            ls.price     = e.price;
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.order_count);
            for (uint32_t cur = lvl.head; cur != kNullIdx; cur = order_pool_[cur].next) {
                const OrderNode& o = order_pool_[cur];
                ls.orders.push_back(OrderSnapshot{o.id, e.price, o.qty, o.side});
            }
            snap.asks.push_back(std::move(ls));
        }
        return snap;
    }

    [[nodiscard]] InvariantResult validate_invariants() const {
        // 1. Free-list integrity (zero leaks / zero cycles).
        if (!order_pool_.validate_free_list()) {
            return InvariantResult::fail("order_pool free-list corrupted or leaked");
        }
        if (!level_pool_.validate_free_list()) {
            return InvariantResult::fail("level_pool free-list corrupted or leaked");
        }

        // 2. Uncrossed book.
        if (!bids_.empty() && !asks_.empty()) {
            if (bids_.back().price >= asks_.back().price) {
                return InvariantResult::fail(
                    "Crossed book: best_bid=" + std::to_string(bids_.back().price) +
                    " >= best_ask=" + std::to_string(asks_.back().price));
            }
        }

        std::unordered_set<OrderId> seen_ids;
        seen_ids.reserve(order_map_.size() * 2 + 16);

        TotalQty calc_bid_qty = 0;
        TotalQty calc_ask_qty = 0;
        size_t   calc_orders  = 0;

        auto check_side = [&](const std::vector<LevelEntry>& vec, Side side,
                              bool ascending, TotalQty& out_qty,
                              const char* name) -> InvariantResult {
            for (size_t i = 0; i < vec.size(); ++i) {
                if (i > 0) {
                    const bool ordered = ascending
                        ? (vec[i - 1].price < vec[i].price)
                        : (vec[i - 1].price > vec[i].price);
                    if (!ordered) {
                        return InvariantResult::fail(
                            std::string(name) + " levels not strictly sorted at idx=" +
                            std::to_string(i));
                    }
                }
                const LevelEntry& e = vec[i];
                if (e.level_idx >= level_pool_.capacity()) {
                    return InvariantResult::fail("Invalid level_idx");
                }
                const PriceLevel& lvl = level_pool_[e.level_idx];
                if (lvl.price != e.price) {
                    return InvariantResult::fail("Level price mismatch with sorted vec");
                }
                if (lvl.order_count == 0 || lvl.head == kNullIdx || lvl.tail == kNullIdx) {
                    return InvariantResult::fail(
                        std::string(name) + " contains empty level at price " +
                        std::to_string(e.price));
                }
                if (order_pool_[lvl.head].prev != kNullIdx ||
                    order_pool_[lvl.tail].next != kNullIdx) {
                    return InvariantResult::fail("Level head/tail boundary link corrupted");
                }

                // Walk forward head -> tail.
                std::vector<uint32_t> fwd;
                fwd.reserve(lvl.order_count);
                uint32_t prev = kNullIdx;
                uint32_t cur  = lvl.head;
                TotalQty lvl_qty = 0;
                while (cur != kNullIdx) {
                    if (cur >= order_pool_.capacity() || fwd.size() > lvl.order_count) {
                        return InvariantResult::fail("Corrupted forward link in level");
                    }
                    const OrderNode& o = order_pool_[cur];
                    if (o.prev != prev) {
                        return InvariantResult::fail("Broken doubly-linked prev pointer");
                    }
                    if (o.qty == 0 || o.side != side || o.level_idx != e.level_idx) {
                        return InvariantResult::fail("OrderNode field invariant violated");
                    }
                    if (!seen_ids.insert(o.id).second) {
                        return InvariantResult::fail("Duplicate OrderId in book");
                    }
                    if (order_map_.find(o.id) != cur) {
                        return InvariantResult::fail("order_map out of sync with OrderNode");
                    }
                    fwd.push_back(cur);
                    lvl_qty += o.qty;
                    prev = cur;
                    cur  = o.next;
                }
                if (prev != lvl.tail || fwd.size() != lvl.order_count || lvl_qty != lvl.total_qty) {
                    return InvariantResult::fail("Level count/tail/total_qty mismatch");
                }
                calc_orders += fwd.size();
                out_qty     += lvl_qty;
            }
            return InvariantResult::pass();
        };

        if (auto r = check_side(bids_, Side::Buy, true, calc_bid_qty, "BID"); !r) return r;
        if (auto r = check_side(asks_, Side::Sell, false, calc_ask_qty, "ASK"); !r) return r;

        if (calc_bid_qty != bid_total_qty_ || calc_ask_qty != ask_total_qty_) {
            return InvariantResult::fail("Book total_qty mismatch");
        }
        if (calc_orders != order_map_.size() || calc_orders != order_pool_.allocated_count()) {
            return InvariantResult::fail("Active order count leak/mismatch");
        }
        if (bids_.size() + asks_.size() != level_pool_.allocated_count()) {
            return InvariantResult::fail("Level pool leak/mismatch");
        }
        return InvariantResult::pass();
    }

private:
    // Compact 32-byte hot node: exactly 2 nodes per 64-byte cache line.
    // trader_id + StpPolicy fit into the former padding bytes (ZERO growth!).
    struct alignas(32) OrderNode {
        OrderId   id;         // 8B
        Quantity  qty;        // 4B
        uint32_t  prev;       // 4B
        uint32_t  next;       // 4B
        uint32_t  level_idx;  // 4B (index into level_pool_)
        uint32_t  trader_id;  // 4B (0 = STP disabled)
        Side      side;       // 1B
        StpPolicy stp;        // 1B
        uint8_t   pad[2];     // 2B
    };
    static_assert(sizeof(OrderNode) == 32);
    static_assert(std::is_trivially_destructible_v<OrderNode>);

    // 32-byte price level metadata stored in level_pool_.
    struct alignas(32) PriceLevel {
        Price    price;        // 8B
        TotalQty total_qty;    // 8B
        uint32_t head;         // 4B
        uint32_t tail;         // 4B
        uint32_t order_count;  // 4B
        uint32_t pad;          // 4B
    };
    static_assert(sizeof(PriceLevel) == 32);
    static_assert(std::is_trivially_destructible_v<PriceLevel>);

    // Entry in contiguous sorted active-level vector (16 bytes -> 4 per cache line).
    struct alignas(16) LevelEntry {
        Price    price;
        uint32_t level_idx;
        uint32_t pad;
    };
    static_assert(sizeof(LevelEntry) == 16);

    static constexpr size_t kLinearSearchThreshold = 48;

    // Finds index of `price` in `vec`, or returns {false, insertion_pos}.
    template <bool Ascending>
    [[nodiscard]] static std::pair<bool, size_t> find_level_pos(
        const std::vector<LevelEntry>& vec, Price price) noexcept {
        const size_t n = vec.size();
        if (n == 0) return {false, 0};

        // Fast linear scan backward from top-of-book when active level count is modest.
        if (n <= kLinearSearchThreshold) {
            size_t i = n;
            while (i > 0) {
                --i;
                const Price p = vec[i].price;
                if (p == price) return {true, i};
                if constexpr (Ascending) {
                    if (p < price) return {false, i + 1};
                } else {
                    if (p > price) return {false, i + 1};
                }
            }
            return {false, 0};
        }

        // Branch-friendly binary search over contiguous 16B entries for large level counts.
        size_t lo = 0;
        size_t hi = n;
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            const Price p = vec[mid].price;
            if (p == price) return {true, mid};
            const bool go_right = Ascending ? (p < price) : (p > price);
            if (go_right) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return {false, lo};
    }

    template <bool Ascending>
    [[nodiscard]] uint32_t find_or_create_level(std::vector<LevelEntry>& vec,
                                                Price price) noexcept {
        auto [found, pos] = find_level_pos<Ascending>(vec, price);
        if (found) [[likely]] {
            return vec[pos].level_idx;
        }
        if (vec.size() >= max_levels_per_side_) [[unlikely]] {
            return kNullIdx;
        }
        const uint32_t lvl_idx = level_pool_.allocate();
        if (lvl_idx == kNullIdx) [[unlikely]] {
            return kNullIdx;
        }
        PriceLevel& lvl = level_pool_[lvl_idx];
        lvl.price       = price;
        lvl.total_qty   = 0;
        lvl.head        = kNullIdx;
        lvl.tail        = kNullIdx;
        lvl.order_count = 0;
        // capacity is pre-reserved to max_levels_per_side_, so zero heap allocations!
        vec.insert(vec.begin() + static_cast<std::ptrdiff_t>(pos),
                   LevelEntry{price, lvl_idx, 0});
        return lvl_idx;
    }

    template <bool Ascending>
    void erase_empty_level(std::vector<LevelEntry>& vec,
                           Price price, uint32_t lvl_idx) noexcept {
        // Common case: top-of-book emptied.
        if (!vec.empty() && vec.back().level_idx == lvl_idx) [[likely]] {
            vec.pop_back();
            level_pool_.deallocate(lvl_idx);
            return;
        }
        auto [found, pos] = find_level_pos<Ascending>(vec, price);
        assert(found && vec[pos].level_idx == lvl_idx);
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(pos));
        level_pool_.deallocate(lvl_idx);
    }

    void link_tail(PriceLevel& lvl, uint32_t node_idx, OrderNode& node) noexcept {
        node.prev = lvl.tail;
        node.next = kNullIdx;
        if (lvl.tail != kNullIdx) {
            order_pool_[lvl.tail].next = node_idx;
        } else {
            lvl.head = node_idx;
        }
        lvl.tail = node_idx;
        ++lvl.order_count;
        lvl.total_qty += node.qty;
    }

    void unlink_node(PriceLevel& lvl, uint32_t node_idx, const OrderNode& node) noexcept {
        (void)node_idx;
        if (node.prev != kNullIdx) {
            order_pool_[node.prev].next = node.next;
        } else {
            lvl.head = node.next;
        }
        if (node.next != kNullIdx) {
            order_pool_[node.next].prev = node.prev;
        } else {
            lvl.tail = node.prev;
        }
        --lvl.order_count;
        lvl.total_qty -= node.qty;
    }

    [[nodiscard]] bool can_fill_completely(const std::vector<LevelEntry>& opp,
                                           Side side, OrderType otype,
                                           Price price, Quantity needed,
                                           uint32_t trader_id, StpPolicy stp) const noexcept {
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);
        TotalQty avail = 0;
        for (size_t i = opp.size(); i > 0; --i) {
            const LevelEntry& e = opp[i - 1];
            if (otype == OrderType::Limit) {
                const bool crosses = (side == Side::Buy)
                                       ? (e.price <= price)
                                       : (e.price >= price);
                if (!crosses) break;
            }
            const PriceLevel& lvl = level_pool_[e.level_idx];
            if (!check_stp) [[likely]] {
                avail += lvl.total_qty;
                if (avail >= needed) return true;
            } else {
                for (uint32_t cur = lvl.head; cur != kNullIdx; cur = order_pool_[cur].next) {
                    const OrderNode& maker = order_pool_[cur];
                    if (maker.trader_id == trader_id) {
                        if (stp == StpPolicy::CancelResting) continue;
                        return false;
                    }
                    avail += maker.qty;
                    if (avail >= needed) return true;
                }
            }
        }
        return false;
    }

    template <typename Sink>
    Quantity match_against(std::vector<LevelEntry>& opp, TotalQty& opp_total_qty,
                           OrderId aggressor_id, Side aggressor_side,
                           OrderType otype, Price limit_price,
                           Quantity qty, uint32_t trader_id, StpPolicy stp,
                           Sink& sink) noexcept {
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);
        const Side maker_side = opposite_side(aggressor_side);
        Quantity remaining = qty;
        while (remaining > 0 && !opp.empty()) {
            const LevelEntry best = opp.back();
            const Price lvl_price = best.price;
            if (otype == OrderType::Limit) {
                const bool crosses = (aggressor_side == Side::Buy)
                                       ? (lvl_price <= limit_price)
                                       : (lvl_price >= limit_price);
                if (!crosses) break;
            }

            PriceLevel& lvl = level_pool_[best.level_idx];
            uint32_t cur       = lvl.head;
            uint32_t lvl_count = lvl.order_count;
            TotalQty lvl_qty   = lvl.total_qty;

            while (remaining > 0 && cur != kNullIdx) {
                OrderNode& maker = order_pool_[cur];
                const uint32_t next_idx = maker.next;

                if (check_stp && maker.trader_id == trader_id) [[unlikely]] {
                    if (stp == StpPolicy::CancelResting) {
                        const Quantity mq = maker.qty;
                        sink(ExecReport{maker.id, aggressor_id, lvl_price, mq,
                                        ExecType::Cancelled, maker_side,
                                        RejectReason::None, kExecFlagStp});
                        order_map_.erase(maker.id);
                        order_pool_.deallocate(cur);
                        --lvl_count;
                        lvl_qty       -= mq;
                        opp_total_qty -= mq;
                        cur = next_idx;
                        continue;
                    }
                    if (stp == StpPolicy::CancelBoth) {
                        const Quantity mq = maker.qty;
                        sink(ExecReport{maker.id, aggressor_id, lvl_price, mq,
                                        ExecType::Cancelled, maker_side,
                                        RejectReason::None, kExecFlagStp});
                        order_map_.erase(maker.id);
                        order_pool_.deallocate(cur);
                        --lvl_count;
                        lvl_qty       -= mq;
                        opp_total_qty -= mq;
                        cur = next_idx;
                    }
                    const Price exp_price = (otype == OrderType::Limit) ? limit_price : 0;
                    sink(ExecReport{aggressor_id, 0, exp_price, remaining,
                                    ExecType::Expired, aggressor_side,
                                    RejectReason::None, kExecFlagStp});
                    remaining = 0;
                    break;
                }

                const Quantity fill_qty = std::min(remaining, maker.qty);
                sink(ExecReport{aggressor_id, maker.id, lvl_price, fill_qty,
                                ExecType::Trade, aggressor_side,
                                RejectReason::None, 0});

                remaining     -= fill_qty;
                maker.qty     -= fill_qty;
                lvl_qty       -= fill_qty;
                opp_total_qty -= fill_qty;

                if (maker.qty == 0) {
                    order_map_.erase(maker.id);
                    order_pool_.deallocate(cur);
                    --lvl_count;
                    cur = next_idx;
                }
            }

            lvl.head        = cur;
            lvl.order_count = lvl_count;
            lvl.total_qty   = lvl_qty;
            if (cur != kNullIdx) {
                order_pool_[cur].prev = kNullIdx;
            } else {
                lvl.tail = kNullIdx;
                opp.pop_back();
                level_pool_.deallocate(best.level_idx);
            }
        }
        return remaining;
    }

    template <bool Ascending>
    [[nodiscard]] RejectReason rest_new_order(std::vector<LevelEntry>& own,
                                              TotalQty& own_total_qty,
                                              OrderId id, Side side,
                                              Price price, Quantity qty,
                                              uint32_t trader_id, StpPolicy stp) noexcept {
        const uint32_t lvl_idx = find_or_create_level<Ascending>(own, price);
        if (lvl_idx == kNullIdx) [[unlikely]] {
            return RejectReason::LevelsFull;
        }
        const uint32_t node_idx = order_pool_.allocate();
        if (node_idx == kNullIdx) [[unlikely]] {
            return RejectReason::PoolFull;
        }
        if (!order_map_.insert(id, node_idx)) [[unlikely]] {
            order_pool_.deallocate(node_idx);
            return RejectReason::MapFull;
        }
        OrderNode& node = order_pool_[node_idx];
        node.id        = id;
        node.qty       = qty;
        node.level_idx = lvl_idx;
        node.trader_id = trader_id;
        node.side      = side;
        node.stp       = stp;
        link_tail(level_pool_[lvl_idx], node_idx, node);
        own_total_qty += qty;
        return RejectReason::None;
    }

    template <typename Sink>
    void add_order(const OrderCommand& cmd, Sink& sink) noexcept {
        if (cmd.order_id == kInvalidOrderId) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::InvalidCommand, 0});
            return;
        }
        if (cmd.qty == 0) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, cmd.price, 0,
                            ExecType::Rejected, cmd.side,
                            RejectReason::InvalidQty, 0});
            return;
        }
        const bool is_gtc_limit =
            (cmd.order_type == OrderType::Limit && cmd.tif == TimeInForce::GTC);

        // Fast path for non-crossing GTC Limit orders: single hash-map probe.
        if (is_gtc_limit) {
            const bool does_not_cross = (cmd.side == Side::Buy)
                ? (asks_.empty() || cmd.price < asks_.back().price)
                : (bids_.empty() || cmd.price > bids_.back().price);
            if (does_not_cross) [[likely]] {
                if (order_pool_.full()) [[unlikely]] {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::PoolFull, 0});
                    return;
                }
                if (order_map_.size() >= order_map_.max_size()) [[unlikely]] {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::MapFull, 0});
                    return;
                }
                const uint32_t lvl_idx = (cmd.side == Side::Buy)
                    ? find_or_create_level<true>(bids_, cmd.price)
                    : find_or_create_level<false>(asks_, cmd.price);
                if (lvl_idx == kNullIdx) [[unlikely]] {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::LevelsFull, 0});
                    return;
                }
                const uint32_t node_idx = order_pool_.allocate();
                if (!order_map_.insert(cmd.order_id, node_idx)) [[unlikely]] {
                    order_pool_.deallocate(node_idx);
                    const RejectReason rr = (order_map_.find(cmd.order_id) != kNullIdx)
                        ? RejectReason::DuplicateId
                        : RejectReason::MapFull;
                    // Remove newly created empty level if we just inserted it.
                    if (level_pool_[lvl_idx].order_count == 0) {
                        if (cmd.side == Side::Buy) {
                            erase_empty_level<true>(bids_, cmd.price, lvl_idx);
                        } else {
                            erase_empty_level<false>(asks_, cmd.price, lvl_idx);
                        }
                    }
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side, rr, 0});
                    return;
                }
                OrderNode& node = order_pool_[node_idx];
                node.id        = cmd.order_id;
                node.qty       = cmd.qty;
                node.level_idx = lvl_idx;
                node.trader_id = cmd.trader_id;
                node.side      = cmd.side;
                node.stp       = cmd.stp;
                link_tail(level_pool_[lvl_idx], node_idx, node);
                if (cmd.side == Side::Buy) {
                    bid_total_qty_ += cmd.qty;
                } else {
                    ask_total_qty_ += cmd.qty;
                }
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Accepted, cmd.side,
                                RejectReason::None, 0});
                return;
            }
        }

        if (order_map_.find(cmd.order_id) != kNullIdx) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::DuplicateId, 0});
            return;
        }

        // Pre-check capacity atomically before matching so partial fills never fail to rest.
        if (is_gtc_limit) {
            if (order_pool_.full()) [[unlikely]] {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, cmd.side,
                                RejectReason::PoolFull, 0});
                return;
            }
            if (order_map_.size() >= order_map_.max_size()) [[unlikely]] {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, cmd.side,
                                RejectReason::MapFull, 0});
                return;
            }
            // Check level capacity only if new price isn't already present.
            if (cmd.side == Side::Buy && bids_.size() >= max_levels_per_side_) [[unlikely]] {
                if (!find_level_pos<true>(bids_, cmd.price).first) {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::LevelsFull, 0});
                    return;
                }
            } else if (cmd.side == Side::Sell && asks_.size() >= max_levels_per_side_) [[unlikely]] {
                if (!find_level_pos<false>(asks_, cmd.price).first) {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::LevelsFull, 0});
                    return;
                }
            }
        }

        if (cmd.tif == TimeInForce::FOK) {
            const bool fillable = (cmd.side == Side::Buy)
                ? can_fill_completely(asks_, cmd.side, cmd.order_type, cmd.price,
                                      cmd.qty, cmd.trader_id, cmd.stp)
                : can_fill_completely(bids_, cmd.side, cmd.order_type, cmd.price,
                                      cmd.qty, cmd.trader_id, cmd.stp);
            if (!fillable) {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Expired, cmd.side,
                                RejectReason::None, 0});
                return;
            }
        }

        const Quantity remaining = (cmd.side == Side::Buy)
            ? match_against(asks_, ask_total_qty_, cmd.order_id, cmd.side,
                            cmd.order_type, cmd.price, cmd.qty,
                            cmd.trader_id, cmd.stp, sink)
            : match_against(bids_, bid_total_qty_, cmd.order_id, cmd.side,
                            cmd.order_type, cmd.price, cmd.qty,
                            cmd.trader_id, cmd.stp, sink);

        if (remaining > 0) {
            if (is_gtc_limit) {
                const RejectReason rr = (cmd.side == Side::Buy)
                    ? rest_new_order<true>(bids_, bid_total_qty_, cmd.order_id,
                                           cmd.side, cmd.price, remaining,
                                           cmd.trader_id, cmd.stp)
                    : rest_new_order<false>(asks_, ask_total_qty_, cmd.order_id,
                                            cmd.side, cmd.price, remaining,
                                            cmd.trader_id, cmd.stp);
                if (rr == RejectReason::None) [[likely]] {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                    ExecType::Accepted, cmd.side,
                                    RejectReason::None, 0});
                } else {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                    ExecType::Rejected, cmd.side, rr, 0});
                }
            } else {
                sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                ExecType::Expired, cmd.side,
                                RejectReason::None, 0});
            }
        }
    }

    template <typename Sink>
    void cancel_order(const OrderCommand& cmd, Sink& sink) noexcept {
        const uint32_t node_idx = order_map_.find(cmd.order_id);
        if (node_idx == kNullIdx) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, 0, 0,
                            ExecType::Rejected, cmd.side,
                            RejectReason::OrderNotFound, 0});
            return;
        }

        const OrderNode& node = order_pool_[node_idx];
        const Side     side      = node.side;
        const Quantity old_qty   = node.qty;
        const uint32_t lvl_idx   = node.level_idx;
        PriceLevel& lvl          = level_pool_[lvl_idx];
        const Price    old_price = lvl.price;

        unlink_node(lvl, node_idx, node);
        if (side == Side::Buy) {
            bid_total_qty_ -= old_qty;
            if (lvl.order_count == 0) {
                erase_empty_level<true>(bids_, old_price, lvl_idx);
            }
        } else {
            ask_total_qty_ -= old_qty;
            if (lvl.order_count == 0) {
                erase_empty_level<false>(asks_, old_price, lvl_idx);
            }
        }

        order_map_.erase(cmd.order_id);
        order_pool_.deallocate(node_idx);

        sink(ExecReport{cmd.order_id, 0, old_price, old_qty,
                        ExecType::Cancelled, side,
                        RejectReason::None, 0});
    }

    template <typename Sink>
    void modify_order(const OrderCommand& cmd, Sink& sink) noexcept {
        const uint32_t node_idx = order_map_.find(cmd.order_id);
        if (node_idx == kNullIdx) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::OrderNotFound, 0});
            return;
        }

        OrderNode& node          = order_pool_[node_idx];
        const Side     side      = node.side;
        const Quantity old_qty   = node.qty;
        const uint32_t old_lvl_i = node.level_idx;
        PriceLevel&    old_lvl   = level_pool_[old_lvl_i];
        const Price    old_price = old_lvl.price;

        // Modify to 0 cancels the resting order.
        if (cmd.qty == 0) {
            unlink_node(old_lvl, node_idx, node);
            if (side == Side::Buy) {
                bid_total_qty_ -= old_qty;
                if (old_lvl.order_count == 0) {
                    erase_empty_level<true>(bids_, old_price, old_lvl_i);
                }
            } else {
                ask_total_qty_ -= old_qty;
                if (old_lvl.order_count == 0) {
                    erase_empty_level<false>(asks_, old_price, old_lvl_i);
                }
            }
            order_map_.erase(cmd.order_id);
            order_pool_.deallocate(node_idx);
            sink(ExecReport{cmd.order_id, 0, old_price, old_qty,
                            ExecType::Cancelled, side,
                            RejectReason::None, 0});
            return;
        }

        // Same price: preserve queue position on decrease, move to tail on increase.
        if (cmd.price == old_price) {
            TotalQty& side_qty = (side == Side::Buy) ? bid_total_qty_ : ask_total_qty_;
            if (cmd.qty <= old_qty) {
                const Quantity delta = old_qty - cmd.qty;
                node.qty          = cmd.qty;
                old_lvl.total_qty -= delta;
                side_qty          -= delta;
            } else {
                const Quantity delta = cmd.qty - old_qty;
                if (old_lvl.tail != node_idx) {
                    unlink_node(old_lvl, node_idx, node);
                    node.qty = cmd.qty;
                    link_tail(old_lvl, node_idx, node);
                } else {
                    node.qty          = cmd.qty;
                    old_lvl.total_qty += delta;
                }
                side_qty += delta;
            }
            sink(ExecReport{cmd.order_id, 0, old_price, cmd.qty,
                            ExecType::Modified, side,
                            RejectReason::None, 0});
            return;
        }

        // Pre-check level capacity before unlinking on reprice.
        if (side == Side::Buy && bids_.size() >= max_levels_per_side_ &&
            old_lvl.order_count > 1) [[unlikely]] {
            if (!find_level_pos<true>(bids_, cmd.price).first) {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, side,
                                RejectReason::LevelsFull, 0});
                return;
            }
        } else if (side == Side::Sell && asks_.size() >= max_levels_per_side_ &&
                   old_lvl.order_count > 1) [[unlikely]] {
            if (!find_level_pos<false>(asks_, cmd.price).first) {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, side,
                                RejectReason::LevelsFull, 0});
                return;
            }
        }

        // Price changed: unlink old position (keeping node_idx + order_map entry ready to reuse).
        unlink_node(old_lvl, node_idx, node);
        if (side == Side::Buy) {
            bid_total_qty_ -= old_qty;
            if (old_lvl.order_count == 0) {
                erase_empty_level<true>(bids_, old_price, old_lvl_i);
            }
        } else {
            ask_total_qty_ -= old_qty;
            if (old_lvl.order_count == 0) {
                erase_empty_level<false>(asks_, old_price, old_lvl_i);
            }
        }

        const Quantity remaining = (side == Side::Buy)
            ? match_against(asks_, ask_total_qty_, cmd.order_id, side,
                            OrderType::Limit, cmd.price, cmd.qty,
                            node.trader_id, node.stp, sink)
            : match_against(bids_, bid_total_qty_, cmd.order_id, side,
                            OrderType::Limit, cmd.price, cmd.qty,
                            node.trader_id, node.stp, sink);

        if (remaining == 0) {
            order_map_.erase(cmd.order_id);
            order_pool_.deallocate(node_idx);
            return;
        }

        // Reuse the existing node_idx and order_map entry at the tail of the new level.
        const uint32_t new_lvl_i = (side == Side::Buy)
            ? find_or_create_level<true>(bids_, cmd.price)
            : find_or_create_level<false>(asks_, cmd.price);
        node.qty       = remaining;
        node.level_idx = new_lvl_i;
        link_tail(level_pool_[new_lvl_i], node_idx, node);
        if (side == Side::Buy) {
            bid_total_qty_ += remaining;
        } else {
            ask_total_qty_ += remaining;
        }
        sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                        ExecType::Modified, side,
                        RejectReason::None, 0});
    }

    SlabPool<OrderNode>     order_pool_;
    SlabPool<PriceLevel>    level_pool_;
    OrderMapT               order_map_;
    std::vector<LevelEntry> bids_;  // ascending; back() = best bid
    std::vector<LevelEntry> asks_;  // descending; back() = best ask
    size_t                  max_levels_per_side_ = 0;
    TotalQty                bid_total_qty_ = 0;
    TotalQty                ask_total_qty_ = 0;
};

} // namespace lob

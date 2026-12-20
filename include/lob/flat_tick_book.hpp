#pragma once

#include "bitset.hpp"
#include "invariants.hpp"
#include "order_map.hpp"
#include "slab_pool.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lob {

// Tier 3 Flagship Engine:
//   - Pre-allocated SlabPool<OrderNode> (32-byte nodes = 2 per 64-byte cache line;
//     trader_id + StpPolicy packed right into existing padding with ZERO growth!)
//   - Intrusive doubly-linked FIFO lists inside each PriceLevel (O(1) cancel/append/pop)
//   - Pluggable OrderId index: OpenAddressingOrderMap, SwissOrderMap (SSE2 SIMD),
//     or DirectOrderIndex (dense sequential IDs)
//   - Flat 32-byte-aligned tick-indexed PriceLevel arrays (no cache-line splits,
//     shift-by-5 indexing, UB-free unsigned bounds check)
//   - 3-level 64-bit HierarchicalBitset per side (strictly O(1) next/prev active level
//     lookup in <= 3 bit-scan instructions — zero scanning over sparse tick gaps!)
//   - Register-hoisted matching loop (flushes PriceLevel metadata once per level)
//   - Optional Self-Trade Prevention (CancelResting / CancelAggressor / CancelBoth)
//   - Optional TrustedUniqueIds template policy to skip duplicate-ID probes on gateways
//     guaranteeing unique OrderIds
//   - ZERO heap allocations on the hot path after construction.
template <size_t NumTicks = 65536,
          typename OrderMapT = OpenAddressingOrderMap,
          bool TrustedUniqueIds = false>
class FlatTickOrderBook {
public:
    static constexpr const char* kName = "FlatTickOrderBook (pool+intrusive+flat_tick+bitset)";
    static constexpr size_t kNoTick = NumTicks;

    explicit FlatTickOrderBook(Price base_price = 0, size_t max_orders = 1'048'576)
        : base_price_(base_price),
          order_pool_(max_orders),
          order_map_(max_orders) {
        const size_t bytes = NumTicks * sizeof(PriceLevel);
        bids_ = static_cast<PriceLevel*>(::operator new(bytes, std::align_val_t{64}));
        asks_ = static_cast<PriceLevel*>(::operator new(bytes, std::align_val_t{64}));
        clear();
    }

    ~FlatTickOrderBook() {
        const size_t bytes = NumTicks * sizeof(PriceLevel);
        if (bids_ != nullptr) {
            ::operator delete(bids_, bytes, std::align_val_t{64});
            bids_ = nullptr;
        }
        if (asks_ != nullptr) {
            ::operator delete(asks_, bytes, std::align_val_t{64});
            asks_ = nullptr;
        }
    }

    FlatTickOrderBook(const FlatTickOrderBook&) = delete;
    FlatTickOrderBook& operator=(const FlatTickOrderBook&) = delete;

    FlatTickOrderBook(FlatTickOrderBook&& other) noexcept
        : base_price_(other.base_price_),
          order_pool_(std::move(other.order_pool_)),
          order_map_(std::move(other.order_map_)),
          bids_(std::exchange(other.bids_, nullptr)),
          asks_(std::exchange(other.asks_, nullptr)),
          bid_bits_(other.bid_bits_),
          ask_bits_(other.ask_bits_),
          best_bid_(other.best_bid_),
          best_ask_(other.best_ask_),
          bid_total_qty_(other.bid_total_qty_),
          ask_total_qty_(other.ask_total_qty_),
          bid_level_count_(other.bid_level_count_),
          ask_level_count_(other.ask_level_count_) {}

    void prefault() noexcept {
        order_pool_.prefault();
        order_map_.clear();
        clear_levels();
    }

    void clear() noexcept {
        order_pool_.reset();
        order_map_.clear();
        clear_levels();
    }

    [[nodiscard]] Price  base_price() const noexcept { return base_price_; }
    [[nodiscard]] Price  max_price()  const noexcept { return base_price_ + static_cast<Price>(NumTicks - 1); }

    void prefetch_order(OrderId id) const noexcept { order_map_.prefetch(id); }

    [[nodiscard]] size_t order_map_memory_bytes() const noexcept {
        return order_map_.memory_bytes();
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
        if (best_bid_ != kNoTick) {
            tob.has_bid  = true;
            tob.best_bid = tick_to_price(best_bid_);
            tob.bid_qty  = bids_[best_bid_].total_qty;
        }
        if (best_ask_ != kNoTick) {
            tob.has_ask  = true;
            tob.best_ask = tick_to_price(best_ask_);
            tob.ask_qty  = asks_[best_ask_].total_qty;
        }
        return tob;
    }

    [[nodiscard]] size_t   active_orders() const noexcept { return order_map_.size(); }
    [[nodiscard]] size_t   bid_level_count() const noexcept { return bid_level_count_; }
    [[nodiscard]] size_t   ask_level_count() const noexcept { return ask_level_count_; }
    [[nodiscard]] TotalQty bid_total_qty() const noexcept { return bid_total_qty_; }
    [[nodiscard]] TotalQty ask_total_qty() const noexcept { return ask_total_qty_; }
    [[nodiscard]] size_t   order_pool_allocated() const noexcept { return order_pool_.allocated_count(); }

    [[nodiscard]] BookSnapshot snapshot() const {
        BookSnapshot snap;
        snap.bid_total_qty = bid_total_qty_;
        snap.ask_total_qty = ask_total_qty_;
        snap.total_orders  = order_map_.size();

        snap.bids.reserve(bid_level_count_);
        for (size_t t = best_bid_; t != kNoTick; t = bid_bits_.find_prev_below(t)) {
            const PriceLevel& lvl = bids_[t];
            LevelSnapshot ls;
            ls.price     = tick_to_price(t);
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.order_count);
            for (uint32_t cur = lvl.head; cur != kNullIdx; cur = order_pool_[cur].next) {
                const OrderNode& o = order_pool_[cur];
                ls.orders.push_back(OrderSnapshot{o.id, ls.price, o.qty, o.side});
            }
            snap.bids.push_back(std::move(ls));
        }

        snap.asks.reserve(ask_level_count_);
        for (size_t t = best_ask_; t != kNoTick; t = ask_bits_.find_next_above(t)) {
            const PriceLevel& lvl = asks_[t];
            LevelSnapshot ls;
            ls.price     = tick_to_price(t);
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.order_count);
            for (uint32_t cur = lvl.head; cur != kNullIdx; cur = order_pool_[cur].next) {
                const OrderNode& o = order_pool_[cur];
                ls.orders.push_back(OrderSnapshot{o.id, ls.price, o.qty, o.side});
            }
            snap.asks.push_back(std::move(ls));
        }
        return snap;
    }

    [[nodiscard]] InvariantResult validate_invariants() const {
        if (!order_pool_.validate_free_list()) {
            return InvariantResult::fail("order_pool free-list corrupted or leaked");
        }
        if (!bid_bits_.validate_summary()) {
            return InvariantResult::fail("bid occupancy bitset summary corrupted");
        }
        if (!ask_bits_.validate_summary()) {
            return InvariantResult::fail("ask occupancy bitset summary corrupted");
        }

        if (best_bid_ != bid_bits_.find_max()) {
            return InvariantResult::fail("best_bid cached tick disagrees with bitset");
        }
        if (best_ask_ != ask_bits_.find_min()) {
            return InvariantResult::fail("best_ask cached tick disagrees with bitset");
        }
        if (best_bid_ != kNoTick && best_ask_ != kNoTick && best_bid_ >= best_ask_) {
            return InvariantResult::fail(
                "Crossed book: best_bid=" + std::to_string(tick_to_price(best_bid_)) +
                " >= best_ask=" + std::to_string(tick_to_price(best_ask_)));
        }

        std::unordered_set<OrderId> seen_ids;
        seen_ids.reserve(order_map_.size() * 2 + 16);

        TotalQty calc_bid_qty = 0;
        TotalQty calc_ask_qty = 0;
        size_t   calc_bid_lvls = 0;
        size_t   calc_ask_lvls = 0;
        size_t   calc_orders   = 0;

        auto check_side = [&](const PriceLevel* arr,
                              const HierarchicalBitset<NumTicks>& bits,
                              Side side, TotalQty& out_qty,
                              size_t& out_lvls, const char* name) -> InvariantResult {
            for (size_t t = 0; t < NumTicks; ++t) {
                const PriceLevel& lvl = arr[t];
                const bool bit_set = bits.test(t);
                if (lvl.order_count == 0) {
                    if (bit_set || lvl.head != kNullIdx || lvl.tail != kNullIdx || lvl.total_qty != 0) {
                        return InvariantResult::fail(
                            std::string(name) + " empty level dirty at tick " + std::to_string(t));
                    }
                    continue;
                }
                if (!bit_set || lvl.head == kNullIdx || lvl.tail == kNullIdx) {
                    return InvariantResult::fail(
                        std::string(name) + " non-empty level missing bit/head/tail at tick " +
                        std::to_string(t));
                }
                if (order_pool_[lvl.head].prev != kNullIdx ||
                    order_pool_[lvl.tail].next != kNullIdx) {
                    return InvariantResult::fail("Level head/tail boundary link corrupted");
                }

                uint32_t prev = kNullIdx;
                uint32_t cur  = lvl.head;
                uint32_t cnt  = 0;
                TotalQty lvl_qty = 0;
                while (cur != kNullIdx) {
                    if (cur >= order_pool_.capacity() || cnt > lvl.order_count) {
                        return InvariantResult::fail("Corrupted forward link in tick level");
                    }
                    const OrderNode& o = order_pool_[cur];
                    if (o.prev != prev) {
                        return InvariantResult::fail("Broken doubly-linked prev pointer");
                    }
                    if (o.qty == 0 || o.side != side || o.tick != static_cast<uint32_t>(t)) {
                        return InvariantResult::fail("OrderNode field invariant violated");
                    }
                    if (!seen_ids.insert(o.id).second) {
                        return InvariantResult::fail("Duplicate OrderId in book");
                    }
                    if (order_map_.find(o.id) != cur) {
                        return InvariantResult::fail("order_map out of sync with OrderNode");
                    }
                    lvl_qty += o.qty;
                    ++cnt;
                    prev = cur;
                    cur  = o.next;
                }
                if (prev != lvl.tail || cnt != lvl.order_count || lvl_qty != lvl.total_qty) {
                    return InvariantResult::fail("Level count/tail/total_qty mismatch");
                }
                out_qty     += lvl_qty;
                calc_orders += cnt;
                ++out_lvls;
            }
            return InvariantResult::pass();
        };

        if (auto r = check_side(bids_, bid_bits_, Side::Buy, calc_bid_qty, calc_bid_lvls, "BID"); !r) return r;
        if (auto r = check_side(asks_, ask_bits_, Side::Sell, calc_ask_qty, calc_ask_lvls, "ASK"); !r) return r;

        if (calc_bid_qty != bid_total_qty_ || calc_ask_qty != ask_total_qty_) {
            return InvariantResult::fail("Book total_qty mismatch");
        }
        if (calc_bid_lvls != bid_level_count_ || calc_ask_lvls != ask_level_count_) {
            return InvariantResult::fail("Level count mismatch");
        }
        if (calc_orders != order_map_.size() || calc_orders != order_pool_.allocated_count()) {
            return InvariantResult::fail("Active order count leak/mismatch");
        }
        return InvariantResult::pass();
    }

private:
    // Compact 32-byte hot node: 2 nodes per 64-byte cache line.
    // Tick index encodes price directly (price = base_price_ + tick).
    // trader_id + StpPolicy fit right inside the former padding bytes (ZERO growth!).
    struct alignas(32) OrderNode {
        OrderId   id;         // 8B (offset 0)
        Quantity  qty;        // 4B (offset 8)
        uint32_t  prev;       // 4B (offset 12)
        uint32_t  next;       // 4B (offset 16)
        uint32_t  tick;       // 4B (offset 20; direct index into bids_ / asks_)
        uint32_t  trader_id;  // 4B (offset 24; 0 = STP disabled)
        Side      side;       // 1B (offset 28)
        StpPolicy stp;        // 1B (offset 29)
        uint8_t   pad[2];     // 2B (offset 30..31)
    };
    static_assert(sizeof(OrderNode) == 32);
    static_assert(std::is_trivially_destructible_v<OrderNode>);

    // 32-byte aligned level entry: 2 levels per 64-byte cache line (ZERO splits!),
    // power-of-2 shift-by-5 indexing (`tick << 5`).
    struct alignas(32) PriceLevel {
        TotalQty total_qty;    // 8B
        uint32_t head;         // 4B
        uint32_t tail;         // 4B
        uint32_t order_count;  // 4B
        uint32_t pad[3];       // 12B
    };
    static_assert(sizeof(PriceLevel) == 32);

    void clear_levels() noexcept {
        for (size_t i = 0; i < NumTicks; ++i) {
            bids_[i] = PriceLevel{0, kNullIdx, kNullIdx, 0, {0, 0, 0}};
            asks_[i] = PriceLevel{0, kNullIdx, kNullIdx, 0, {0, 0, 0}};
        }
        bid_bits_.clear();
        ask_bits_.clear();
        best_bid_        = kNoTick;
        best_ask_        = kNoTick;
        bid_total_qty_   = 0;
        ask_total_qty_   = 0;
        bid_level_count_ = 0;
        ask_level_count_ = 0;
    }

    // UB-free single unsigned comparison (handles extreme INT64_MIN/INT64_MAX safely).
    [[nodiscard]] bool price_to_tick(Price price, size_t& tick) const noexcept {
        const uint64_t offset =
            static_cast<uint64_t>(price) - static_cast<uint64_t>(base_price_);
        if (offset >= NumTicks) [[unlikely]] {
            return false;
        }
        tick = static_cast<size_t>(offset);
        return true;
    }

    [[nodiscard]] Price tick_to_price(size_t tick) const noexcept {
        return base_price_ + static_cast<Price>(tick);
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

    void unlink_node(PriceLevel& lvl, const OrderNode& node) noexcept {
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

    void activate_bid_tick(size_t tick) noexcept {
        bid_bits_.set(tick);
        ++bid_level_count_;
        if (best_bid_ == kNoTick || tick > best_bid_) {
            best_bid_ = tick;
        }
    }

    void deactivate_bid_tick(size_t tick) noexcept {
        bid_bits_.reset(tick);
        --bid_level_count_;
        if (tick == best_bid_) {
            best_bid_ = bid_bits_.find_prev_below(tick);
        }
    }

    void activate_ask_tick(size_t tick) noexcept {
        ask_bits_.set(tick);
        ++ask_level_count_;
        if (best_ask_ == kNoTick || tick < best_ask_) {
            best_ask_ = tick;
        }
    }

    void deactivate_ask_tick(size_t tick) noexcept {
        ask_bits_.reset(tick);
        --ask_level_count_;
        if (tick == best_ask_) {
            best_ask_ = ask_bits_.find_next_above(tick);
        }
    }

    [[nodiscard]] bool can_fill_completely(Side side, OrderType otype,
                                           size_t limit_tick, Quantity needed,
                                           uint32_t trader_id, StpPolicy stp) const noexcept {
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);
        TotalQty avail = 0;
        if (side == Side::Buy) {
            for (size_t t = best_ask_; t != kNoTick; t = ask_bits_.find_next_above(t)) {
                if (otype == OrderType::Limit && t > limit_tick) break;
                if (!check_stp) [[likely]] {
                    avail += asks_[t].total_qty;
                    if (avail >= needed) return true;
                } else {
                    for (uint32_t cur = asks_[t].head; cur != kNullIdx; cur = order_pool_[cur].next) {
                        const OrderNode& maker = order_pool_[cur];
                        if (maker.trader_id == trader_id) {
                            if (stp == StpPolicy::CancelResting) continue;
                            return false;  // CancelAggressor / CancelBoth stops before full fill
                        }
                        avail += maker.qty;
                        if (avail >= needed) return true;
                    }
                }
            }
        } else {
            for (size_t t = best_bid_; t != kNoTick; t = bid_bits_.find_prev_below(t)) {
                if (otype == OrderType::Limit && t < limit_tick) break;
                if (!check_stp) [[likely]] {
                    avail += bids_[t].total_qty;
                    if (avail >= needed) return true;
                } else {
                    for (uint32_t cur = bids_[t].head; cur != kNullIdx; cur = order_pool_[cur].next) {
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
        }
        return false;
    }

    template <Side AggressorSide, typename Sink>
    Quantity match_against(OrderId aggressor_id, OrderType otype,
                           size_t limit_tick, Quantity qty,
                           uint32_t trader_id, StpPolicy stp,
                           Sink& sink) noexcept {
        constexpr bool is_buy = (AggressorSide == Side::Buy);
        constexpr Side maker_side = is_buy ? Side::Sell : Side::Buy;
        PriceLevel* opp_arr = is_buy ? asks_ : bids_;
        HierarchicalBitset<NumTicks>& opp_bits = is_buy ? ask_bits_ : bid_bits_;
        size_t& best_opp = is_buy ? best_ask_ : best_bid_;
        size_t& opp_lvl_cnt = is_buy ? ask_level_count_ : bid_level_count_;
        TotalQty opp_total_qty = is_buy ? ask_total_qty_ : bid_total_qty_;
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);

        Quantity remaining = qty;
        while (remaining > 0 && best_opp != kNoTick) {
            const size_t t = best_opp;
            if (otype == OrderType::Limit) {
                const bool crosses = is_buy ? (t <= limit_tick) : (t >= limit_tick);
                if (!crosses) break;
            }

            const Price lvl_price = tick_to_price(t);
            PriceLevel& lvl = opp_arr[t];

            // Hoist level metadata into registers; flush once on level exit.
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
                    // CancelAggressor or CancelBoth: expire remaining aggressor and stop.
                    const Price exp_price = (otype == OrderType::Limit) ? tick_to_price(limit_tick) : 0;
                    sink(ExecReport{aggressor_id, 0, exp_price, remaining,
                                    ExecType::Expired, AggressorSide,
                                    RejectReason::None, kExecFlagStp});
                    remaining = 0;
                    break;
                }

                const Quantity fill_qty = std::min(remaining, maker.qty);
                sink(ExecReport{aggressor_id, maker.id, lvl_price, fill_qty,
                                ExecType::Trade, AggressorSide,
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
                opp_bits.reset(t);
                --opp_lvl_cnt;
                best_opp = is_buy ? opp_bits.find_next_above(t)
                                  : opp_bits.find_prev_below(t);
            }
        }

        if constexpr (is_buy) {
            ask_total_qty_ = opp_total_qty;
        } else {
            bid_total_qty_ = opp_total_qty;
        }
        return remaining;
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

        size_t tick = 0;
        if (cmd.order_type == OrderType::Limit) {
            if (!price_to_tick(cmd.price, tick)) [[unlikely]] {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, cmd.side,
                                RejectReason::PriceOutOfRange, 0});
                return;
            }
        }

        const bool is_gtc_limit =
            (cmd.order_type == OrderType::Limit && cmd.tif == TimeInForce::GTC);

        // Fast path for non-crossing GTC Limit orders (common case in L3 books):
        // skips match_against and performs a single hash-map probe (insert checks duplicates).
        if (is_gtc_limit) {
            const bool does_not_cross = (cmd.side == Side::Buy)
                ? (best_ask_ == kNoTick || tick < best_ask_)
                : (best_bid_ == kNoTick || tick > best_bid_);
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
                const uint32_t node_idx = order_pool_.allocate();
                if (!order_map_.insert(cmd.order_id, node_idx)) [[unlikely]] {
                    order_pool_.deallocate(node_idx);
                    sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                    ExecType::Rejected, cmd.side,
                                    (order_map_.find(cmd.order_id) != kNullIdx)
                                        ? RejectReason::DuplicateId
                                        : RejectReason::MapFull,
                                    0});
                    return;
                }

                OrderNode& node = order_pool_[node_idx];
                node.id        = cmd.order_id;
                node.qty       = cmd.qty;
                node.tick      = static_cast<uint32_t>(tick);
                node.trader_id = cmd.trader_id;
                node.side      = cmd.side;
                node.stp       = cmd.stp;

                if (cmd.side == Side::Buy) {
                    PriceLevel& lvl = bids_[tick];
                    if (lvl.order_count == 0) activate_bid_tick(tick);
                    link_tail(lvl, node_idx, node);
                    bid_total_qty_ += cmd.qty;
                } else {
                    PriceLevel& lvl = asks_[tick];
                    if (lvl.order_count == 0) activate_ask_tick(tick);
                    link_tail(lvl, node_idx, node);
                    ask_total_qty_ += cmd.qty;
                }
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Accepted, cmd.side,
                                RejectReason::None, 0});
                return;
            }
        }

        if constexpr (!TrustedUniqueIds) {
            if (order_map_.find(cmd.order_id) != kNullIdx) [[unlikely]] {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Rejected, cmd.side,
                                RejectReason::DuplicateId, 0});
                return;
            }
        }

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
        }

        if (cmd.tif == TimeInForce::FOK) {
            if (!can_fill_completely(cmd.side, cmd.order_type, tick, cmd.qty,
                                     cmd.trader_id, cmd.stp)) {
                sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                                ExecType::Expired, cmd.side,
                                RejectReason::None, 0});
                return;
            }
        }

        const Quantity remaining = (cmd.side == Side::Buy)
            ? match_against<Side::Buy>(cmd.order_id, cmd.order_type, tick, cmd.qty,
                                       cmd.trader_id, cmd.stp, sink)
            : match_against<Side::Sell>(cmd.order_id, cmd.order_type, tick, cmd.qty,
                                        cmd.trader_id, cmd.stp, sink);

        if (remaining > 0) {
            if (is_gtc_limit) {
                const uint32_t node_idx = order_pool_.allocate();
                if (node_idx == kNullIdx) [[unlikely]] {
                    sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::PoolFull, 0});
                    return;
                }
                if (!order_map_.insert(cmd.order_id, node_idx)) [[unlikely]] {
                    order_pool_.deallocate(node_idx);
                    sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                    ExecType::Rejected, cmd.side,
                                    RejectReason::MapFull, 0});
                    return;
                }

                OrderNode& node = order_pool_[node_idx];
                node.id        = cmd.order_id;
                node.qty       = remaining;
                node.tick      = static_cast<uint32_t>(tick);
                node.trader_id = cmd.trader_id;
                node.side      = cmd.side;
                node.stp       = cmd.stp;

                if (cmd.side == Side::Buy) {
                    PriceLevel& lvl = bids_[tick];
                    if (lvl.order_count == 0) activate_bid_tick(tick);
                    link_tail(lvl, node_idx, node);
                    bid_total_qty_ += remaining;
                } else {
                    PriceLevel& lvl = asks_[tick];
                    if (lvl.order_count == 0) activate_ask_tick(tick);
                    link_tail(lvl, node_idx, node);
                    ask_total_qty_ += remaining;
                }
                sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                                ExecType::Accepted, cmd.side,
                                RejectReason::None, 0});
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

        const OrderNode& node    = order_pool_[node_idx];
        const Side     side      = node.side;
        const Quantity old_qty   = node.qty;
        const size_t   tick      = node.tick;
        const Price    old_price = tick_to_price(tick);

        if (side == Side::Buy) {
            PriceLevel& lvl = bids_[tick];
            unlink_node(lvl, node);
            bid_total_qty_ -= old_qty;
            if (lvl.order_count == 0) deactivate_bid_tick(tick);
        } else {
            PriceLevel& lvl = asks_[tick];
            unlink_node(lvl, node);
            ask_total_qty_ -= old_qty;
            if (lvl.order_count == 0) deactivate_ask_tick(tick);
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
        const size_t   old_tick  = node.tick;
        const Price    old_price = tick_to_price(old_tick);

        if (cmd.qty == 0) {
            if (side == Side::Buy) {
                PriceLevel& lvl = bids_[old_tick];
                unlink_node(lvl, node);
                bid_total_qty_ -= old_qty;
                if (lvl.order_count == 0) deactivate_bid_tick(old_tick);
            } else {
                PriceLevel& lvl = asks_[old_tick];
                unlink_node(lvl, node);
                ask_total_qty_ -= old_qty;
                if (lvl.order_count == 0) deactivate_ask_tick(old_tick);
            }
            order_map_.erase(cmd.order_id);
            order_pool_.deallocate(node_idx);
            sink(ExecReport{cmd.order_id, 0, old_price, old_qty,
                            ExecType::Cancelled, side,
                            RejectReason::None, 0});
            return;
        }

        size_t new_tick = 0;
        if (!price_to_tick(cmd.price, new_tick)) [[unlikely]] {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, side,
                            RejectReason::PriceOutOfRange, 0});
            return;
        }

        // Same price tick: keep queue priority on decrease/equal, move to tail on increase.
        if (new_tick == old_tick) {
            PriceLevel& lvl  = (side == Side::Buy) ? bids_[old_tick] : asks_[old_tick];
            TotalQty& side_q = (side == Side::Buy) ? bid_total_qty_  : ask_total_qty_;
            if (cmd.qty <= old_qty) {
                const Quantity delta = old_qty - cmd.qty;
                node.qty      = cmd.qty;
                lvl.total_qty -= delta;
                side_q        -= delta;
            } else {
                const Quantity delta = cmd.qty - old_qty;
                if (lvl.tail != node_idx) {
                    unlink_node(lvl, node);
                    node.qty = cmd.qty;
                    link_tail(lvl, node_idx, node);
                } else {
                    node.qty      = cmd.qty;
                    lvl.total_qty += delta;
                }
                side_q += delta;
            }
            sink(ExecReport{cmd.order_id, 0, old_price, cmd.qty,
                            ExecType::Modified, side,
                            RejectReason::None, 0});
            return;
        }

        // Price changed: unlink old position while keeping node_idx + order_map entry ready.
        if (side == Side::Buy) {
            PriceLevel& old_lvl = bids_[old_tick];
            unlink_node(old_lvl, node);
            bid_total_qty_ -= old_qty;
            if (old_lvl.order_count == 0) deactivate_bid_tick(old_tick);
        } else {
            PriceLevel& old_lvl = asks_[old_tick];
            unlink_node(old_lvl, node);
            ask_total_qty_ -= old_qty;
            if (old_lvl.order_count == 0) deactivate_ask_tick(old_tick);
        }

        const Quantity remaining = (side == Side::Buy)
            ? match_against<Side::Buy>(cmd.order_id, OrderType::Limit, new_tick, cmd.qty,
                                       node.trader_id, node.stp, sink)
            : match_against<Side::Sell>(cmd.order_id, OrderType::Limit, new_tick, cmd.qty,
                                        node.trader_id, node.stp, sink);

        if (remaining == 0) {
            order_map_.erase(cmd.order_id);
            order_pool_.deallocate(node_idx);
            return;
        }

        node.qty  = remaining;
        node.tick = static_cast<uint32_t>(new_tick);
        if (side == Side::Buy) {
            PriceLevel& lvl = bids_[new_tick];
            if (lvl.order_count == 0) activate_bid_tick(new_tick);
            link_tail(lvl, node_idx, node);
            bid_total_qty_ += remaining;
        } else {
            PriceLevel& lvl = asks_[new_tick];
            if (lvl.order_count == 0) activate_ask_tick(new_tick);
            link_tail(lvl, node_idx, node);
            ask_total_qty_ += remaining;
        }
        sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                        ExecType::Modified, side,
                        RejectReason::None, 0});
    }

    Price                        base_price_ = 0;
    SlabPool<OrderNode>          order_pool_;
    OrderMapT                    order_map_;
    PriceLevel*                  bids_ = nullptr;
    PriceLevel*                  asks_ = nullptr;
    HierarchicalBitset<NumTicks> bid_bits_;
    HierarchicalBitset<NumTicks> ask_bits_;
    size_t                       best_bid_        = kNoTick;
    size_t                       best_ask_        = kNoTick;
    TotalQty                     bid_total_qty_   = 0;
    TotalQty                     ask_total_qty_   = 0;
    size_t                       bid_level_count_ = 0;
    size_t                       ask_level_count_ = 0;
};

} // namespace lob

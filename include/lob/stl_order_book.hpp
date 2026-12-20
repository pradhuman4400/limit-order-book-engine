#pragma once

#include "invariants.hpp"
#include "types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace lob {

// Tier 1 Baseline: standard STL containers.
//   - std::map<Price, Level>   -> red-black tree, heap node per price level
//   - std::list<Order>         -> doubly-linked list, heap node per order
//   - std::unordered_map       -> chained hash table, heap node per active order
//
// Used both as the performance baseline and as the reference oracle in
// differential testing against the optimized engines.
class StlOrderBook {
public:
    static constexpr const char* kName = "StlOrderBook (map+list+unordered_map)";

    explicit StlOrderBook(size_t reserve_hint = 0) {
        if (reserve_hint > 0) {
            index_.reserve(reserve_hint);
        }
    }

    void clear() {
        bids_.clear();
        asks_.clear();
        index_.clear();
        bid_total_qty_ = 0;
        ask_total_qty_ = 0;
    }

    template <typename Sink = NullSink>
    void process(const OrderCommand& cmd, Sink&& sink = Sink{}) {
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
            tob.has_bid  = true;
            tob.best_bid = bids_.begin()->first;
            tob.bid_qty  = bids_.begin()->second.total_qty;
        }
        if (!asks_.empty()) {
            tob.has_ask  = true;
            tob.best_ask = asks_.begin()->first;
            tob.ask_qty  = asks_.begin()->second.total_qty;
        }
        return tob;
    }

    [[nodiscard]] size_t   active_orders() const noexcept { return index_.size(); }
    [[nodiscard]] size_t   bid_level_count() const noexcept { return bids_.size(); }
    [[nodiscard]] size_t   ask_level_count() const noexcept { return asks_.size(); }
    [[nodiscard]] TotalQty bid_total_qty() const noexcept { return bid_total_qty_; }
    [[nodiscard]] TotalQty ask_total_qty() const noexcept { return ask_total_qty_; }

    [[nodiscard]] BookSnapshot snapshot() const {
        BookSnapshot snap;
        snap.bid_total_qty = bid_total_qty_;
        snap.ask_total_qty = ask_total_qty_;
        snap.total_orders  = index_.size();

        snap.bids.reserve(bids_.size());
        for (const auto& [price, lvl] : bids_) {
            LevelSnapshot ls;
            ls.price     = price;
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.orders.size());
            for (const auto& o : lvl.orders) {
                ls.orders.push_back(OrderSnapshot{o.id, o.price, o.qty, o.side});
            }
            snap.bids.push_back(std::move(ls));
        }

        snap.asks.reserve(asks_.size());
        for (const auto& [price, lvl] : asks_) {
            LevelSnapshot ls;
            ls.price     = price;
            ls.total_qty = lvl.total_qty;
            ls.orders.reserve(lvl.orders.size());
            for (const auto& o : lvl.orders) {
                ls.orders.push_back(OrderSnapshot{o.id, o.price, o.qty, o.side});
            }
            snap.asks.push_back(std::move(ls));
        }
        return snap;
    }

    [[nodiscard]] InvariantResult validate_invariants() const {
        // 1. Uncrossed book
        if (!bids_.empty() && !asks_.empty()) {
            if (bids_.begin()->first >= asks_.begin()->first) {
                return InvariantResult::fail(
                    "Crossed book: best_bid=" + std::to_string(bids_.begin()->first) +
                    " >= best_ask=" + std::to_string(asks_.begin()->first));
            }
        }

        std::unordered_set<OrderId> seen_ids;
        seen_ids.reserve(index_.size() * 2 + 16);

        TotalQty calc_bid_qty = 0;
        TotalQty calc_ask_qty = 0;
        size_t   calc_orders  = 0;

        auto check_side = [&](const auto& book, Side expected_side,
                              TotalQty& out_qty, const char* name) -> InvariantResult {
            for (const auto& [price, lvl] : book) {
                if (lvl.orders.empty()) {
                    return InvariantResult::fail(std::string(name) + " has empty level at price " +
                                                 std::to_string(price));
                }
                TotalQty lvl_qty = 0;
                for (const auto& o : lvl.orders) {
                    if (o.qty == 0) {
                        return InvariantResult::fail("Zero-qty resting order id=" +
                                                     std::to_string(o.id));
                    }
                    if (o.side != expected_side) {
                        return InvariantResult::fail("Order side mismatch id=" +
                                                     std::to_string(o.id));
                    }
                    if (o.price != price) {
                        return InvariantResult::fail("Order price mismatch id=" +
                                                     std::to_string(o.id));
                    }
                    if (!seen_ids.insert(o.id).second) {
                        return InvariantResult::fail("Duplicate order id=" +
                                                     std::to_string(o.id));
                    }
                    auto it = index_.find(o.id);
                    if (it == index_.end() || it->second.price != price ||
                        it->second.side != expected_side || it->second.it->id != o.id) {
                        return InvariantResult::fail("Index mismatch for order id=" +
                                                     std::to_string(o.id));
                    }
                    lvl_qty += o.qty;
                    ++calc_orders;
                }
                if (lvl_qty != lvl.total_qty) {
                    return InvariantResult::fail(
                        std::string(name) + " level qty mismatch at price " +
                        std::to_string(price));
                }
                out_qty += lvl_qty;
            }
            return InvariantResult::pass();
        };

        if (auto r = check_side(bids_, Side::Buy, calc_bid_qty, "BID"); !r) return r;
        if (auto r = check_side(asks_, Side::Sell, calc_ask_qty, "ASK"); !r) return r;

        if (calc_bid_qty != bid_total_qty_) {
            return InvariantResult::fail("bid_total_qty mismatch");
        }
        if (calc_ask_qty != ask_total_qty_) {
            return InvariantResult::fail("ask_total_qty mismatch");
        }
        if (calc_orders != index_.size()) {
            return InvariantResult::fail("index size mismatch");
        }
        return InvariantResult::pass();
    }

private:
    struct Order {
        OrderId   id;
        Price     price;
        Quantity  qty;
        Side      side;
        uint32_t  trader_id;
        StpPolicy stp;
    };

    struct PriceLevel {
        std::list<Order> orders;
        TotalQty         total_qty = 0;
    };

    using BidMap  = std::map<Price, PriceLevel, std::greater<Price>>;
    using AskMap  = std::map<Price, PriceLevel, std::less<Price>>;
    using ListIt  = std::list<Order>::iterator;

    struct Locator {
        Side   side;
        Price  price;
        ListIt it;
    };

    template <typename OppMap, typename Sink>
    static bool can_fill_completely(const OppMap& opp, Side side,
                                    OrderType otype, Price price,
                                    Quantity needed,
                                    uint32_t trader_id, StpPolicy stp) noexcept {
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);
        TotalQty avail = 0;
        for (const auto& [lvl_price, lvl] : opp) {
            if (otype == OrderType::Limit) {
                const bool crosses = (side == Side::Buy)
                                       ? (lvl_price <= price)
                                       : (lvl_price >= price);
                if (!crosses) break;
            }
            if (!check_stp) {
                avail += lvl.total_qty;
                if (avail >= needed) return true;
            } else {
                for (const auto& maker : lvl.orders) {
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

    template <typename OppMap, typename Sink>
    Quantity match_against(OppMap& opp, TotalQty& opp_total_qty,
                           OrderId aggressor_id, Side aggressor_side,
                           OrderType otype, Price limit_price,
                           Quantity qty, uint32_t trader_id, StpPolicy stp,
                           Sink& sink) {
        const bool check_stp = (trader_id != 0 && stp != StpPolicy::None);
        const Side maker_side = opposite_side(aggressor_side);
        Quantity remaining = qty;
        while (remaining > 0 && !opp.empty()) {
            auto lvl_it = opp.begin();
            const Price lvl_price = lvl_it->first;
            if (otype == OrderType::Limit) {
                const bool crosses = (aggressor_side == Side::Buy)
                                       ? (lvl_price <= limit_price)
                                       : (lvl_price >= limit_price);
                if (!crosses) break;
            }

            PriceLevel& lvl = lvl_it->second;
            while (remaining > 0 && !lvl.orders.empty()) {
                Order& maker = lvl.orders.front();
                if (check_stp && maker.trader_id == trader_id) {
                    if (stp == StpPolicy::CancelResting) {
                        const Quantity mq = maker.qty;
                        sink(ExecReport{maker.id, aggressor_id, lvl_price, mq,
                                        ExecType::Cancelled, maker_side,
                                        RejectReason::None, kExecFlagStp});
                        lvl.total_qty -= mq;
                        opp_total_qty -= mq;
                        index_.erase(maker.id);
                        lvl.orders.pop_front();
                        continue;
                    }
                    if (stp == StpPolicy::CancelBoth) {
                        const Quantity mq = maker.qty;
                        sink(ExecReport{maker.id, aggressor_id, lvl_price, mq,
                                        ExecType::Cancelled, maker_side,
                                        RejectReason::None, kExecFlagStp});
                        lvl.total_qty -= mq;
                        opp_total_qty -= mq;
                        index_.erase(maker.id);
                        lvl.orders.pop_front();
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
                lvl.total_qty -= fill_qty;
                opp_total_qty -= fill_qty;

                if (maker.qty == 0) {
                    index_.erase(maker.id);
                    lvl.orders.pop_front();
                }
            }

            if (lvl.orders.empty()) {
                opp.erase(lvl_it);
            }
        }
        return remaining;
    }

    template <typename OwnMap>
    void rest_order(OwnMap& own, TotalQty& own_total_qty,
                    OrderId id, Side side, Price price, Quantity qty,
                    uint32_t trader_id, StpPolicy stp) {
        PriceLevel& lvl = own[price];
        lvl.orders.push_back(Order{id, price, qty, side, trader_id, stp});
        auto it = std::prev(lvl.orders.end());
        lvl.total_qty += qty;
        own_total_qty += qty;
        index_.emplace(id, Locator{side, price, it});
    }

    template <typename Sink>
    void add_order(const OrderCommand& cmd, Sink& sink) {
        if (cmd.order_id == kInvalidOrderId) {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::InvalidCommand, 0});
            return;
        }
        if (cmd.qty == 0) {
            sink(ExecReport{cmd.order_id, 0, cmd.price, 0,
                            ExecType::Rejected, cmd.side,
                            RejectReason::InvalidQty, 0});
            return;
        }
        if (index_.find(cmd.order_id) != index_.end()) {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::DuplicateId, 0});
            return;
        }

        // FOK pre-check: zero state mutation if insufficient liquidity.
        if (cmd.tif == TimeInForce::FOK) {
            const bool fillable = (cmd.side == Side::Buy)
                ? can_fill_completely<AskMap, Sink>(asks_, cmd.side, cmd.order_type, cmd.price,
                                                    cmd.qty, cmd.trader_id, cmd.stp)
                : can_fill_completely<BidMap, Sink>(bids_, cmd.side, cmd.order_type, cmd.price,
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
            if (cmd.order_type == OrderType::Limit && cmd.tif == TimeInForce::GTC) {
                if (cmd.side == Side::Buy) {
                    rest_order(bids_, bid_total_qty_, cmd.order_id, cmd.side, cmd.price,
                               remaining, cmd.trader_id, cmd.stp);
                } else {
                    rest_order(asks_, ask_total_qty_, cmd.order_id, cmd.side, cmd.price,
                               remaining, cmd.trader_id, cmd.stp);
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

    template <typename OwnMap>
    void remove_from_level(OwnMap& own, TotalQty& own_total_qty,
                           Price price, ListIt it) {
        auto lvl_it = own.find(price);
        PriceLevel& lvl = lvl_it->second;
        lvl.total_qty -= it->qty;
        own_total_qty -= it->qty;
        lvl.orders.erase(it);
        if (lvl.orders.empty()) {
            own.erase(lvl_it);
        }
    }

    template <typename Sink>
    void cancel_order(const OrderCommand& cmd, Sink& sink) {
        auto map_it = index_.find(cmd.order_id);
        if (map_it == index_.end()) {
            sink(ExecReport{cmd.order_id, 0, 0, 0,
                            ExecType::Rejected, cmd.side,
                            RejectReason::OrderNotFound, 0});
            return;
        }

        const Locator loc = map_it->second;
        const Quantity old_qty = loc.it->qty;
        if (loc.side == Side::Buy) {
            remove_from_level(bids_, bid_total_qty_, loc.price, loc.it);
        } else {
            remove_from_level(asks_, ask_total_qty_, loc.price, loc.it);
        }
        index_.erase(map_it);

        sink(ExecReport{cmd.order_id, 0, loc.price, old_qty,
                        ExecType::Cancelled, loc.side,
                        RejectReason::None, 0});
    }

    template <typename Sink>
    void modify_order(const OrderCommand& cmd, Sink& sink) {
        auto map_it = index_.find(cmd.order_id);
        if (map_it == index_.end()) {
            sink(ExecReport{cmd.order_id, 0, cmd.price, cmd.qty,
                            ExecType::Rejected, cmd.side,
                            RejectReason::OrderNotFound, 0});
            return;
        }

        Locator& loc = map_it->second;
        const Side side = loc.side;
        const Price old_price = loc.price;
        const Quantity old_qty = loc.it->qty;

        // Modify qty to 0 acts as Cancel.
        if (cmd.qty == 0) {
            if (side == Side::Buy) {
                remove_from_level(bids_, bid_total_qty_, old_price, loc.it);
            } else {
                remove_from_level(asks_, ask_total_qty_, old_price, loc.it);
            }
            index_.erase(map_it);
            sink(ExecReport{cmd.order_id, 0, old_price, old_qty,
                            ExecType::Cancelled, side,
                            RejectReason::None, 0});
            return;
        }

        // Same price: preserve priority on qty decrease/equal, lose priority on increase.
        if (cmd.price == old_price) {
            if (cmd.qty <= old_qty) {
                const Quantity delta = old_qty - cmd.qty;
                loc.it->qty = cmd.qty;
                if (side == Side::Buy) {
                    bids_[old_price].total_qty -= delta;
                    bid_total_qty_ -= delta;
                } else {
                    asks_[old_price].total_qty -= delta;
                    ask_total_qty_ -= delta;
                }
            } else {
                const Quantity delta = cmd.qty - old_qty;
                if (side == Side::Buy) {
                    PriceLevel& lvl = bids_[old_price];
                    lvl.orders.splice(lvl.orders.end(), lvl.orders, loc.it);
                    loc.it->qty = cmd.qty;
                    lvl.total_qty += delta;
                    bid_total_qty_ += delta;
                } else {
                    PriceLevel& lvl = asks_[old_price];
                    lvl.orders.splice(lvl.orders.end(), lvl.orders, loc.it);
                    loc.it->qty = cmd.qty;
                    lvl.total_qty += delta;
                    ask_total_qty_ += delta;
                }
            }
            sink(ExecReport{cmd.order_id, 0, old_price, cmd.qty,
                            ExecType::Modified, side,
                            RejectReason::None, 0});
            return;
        }

        // Price changed: always loses queue priority; remove, match if crossing, rest remainder.
        const uint32_t  trader_id = loc.it->trader_id;
        const StpPolicy stp       = loc.it->stp;
        if (side == Side::Buy) {
            remove_from_level(bids_, bid_total_qty_, old_price, loc.it);
        } else {
            remove_from_level(asks_, ask_total_qty_, old_price, loc.it);
        }
        index_.erase(map_it);

        const Quantity remaining = (side == Side::Buy)
            ? match_against(asks_, ask_total_qty_, cmd.order_id, side,
                            OrderType::Limit, cmd.price, cmd.qty, trader_id, stp, sink)
            : match_against(bids_, bid_total_qty_, cmd.order_id, side,
                            OrderType::Limit, cmd.price, cmd.qty, trader_id, stp, sink);

        if (remaining > 0) {
            if (side == Side::Buy) {
                rest_order(bids_, bid_total_qty_, cmd.order_id, side, cmd.price,
                           remaining, trader_id, stp);
            } else {
                rest_order(asks_, ask_total_qty_, cmd.order_id, side, cmd.price,
                           remaining, trader_id, stp);
            }
            sink(ExecReport{cmd.order_id, 0, cmd.price, remaining,
                            ExecType::Modified, side,
                            RejectReason::None, 0});
        }
    }

    BidMap                                  bids_;
    AskMap                                  asks_;
    std::unordered_map<OrderId, Locator>    index_;
    TotalQty                                bid_total_qty_ = 0;
    TotalQty                                ask_total_qty_ = 0;
};

} // namespace lob

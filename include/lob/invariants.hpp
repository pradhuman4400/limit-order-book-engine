#pragma once

#include "types.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace lob {

struct OrderSnapshot {
    OrderId  id    = 0;
    Price    price = 0;
    Quantity qty   = 0;
    Side     side  = Side::Buy;

    bool operator==(const OrderSnapshot&) const noexcept = default;
};

struct LevelSnapshot {
    Price                      price     = 0;
    TotalQty                   total_qty = 0;
    std::vector<OrderSnapshot> orders;  // Strict FIFO order (head = front of queue)

    bool operator==(const LevelSnapshot&) const noexcept = default;
};

// Complete L3 book snapshot ordered from best price to worst price on each side.
struct BookSnapshot {
    std::vector<LevelSnapshot> bids;  // Highest price first
    std::vector<LevelSnapshot> asks;  // Lowest price first
    TotalQty                   bid_total_qty = 0;
    TotalQty                   ask_total_qty = 0;
    size_t                     total_orders  = 0;

    bool operator==(const BookSnapshot&) const noexcept = default;
};

struct InvariantResult {
    bool        ok = true;
    std::string message;

    explicit operator bool() const noexcept { return ok; }

    static InvariantResult pass() { return InvariantResult{true, {}}; }
    static InvariantResult fail(std::string msg) {
        return InvariantResult{false, std::move(msg)};
    }
};

// Returns empty string if identical, or a human-readable description of the first mismatch.
inline std::string diff_snapshots(const BookSnapshot& a,
                                  const BookSnapshot& b,
                                  const char* name_a = "A",
                                  const char* name_b = "B") {
    std::ostringstream oss;
    if (a.total_orders != b.total_orders) {
        oss << "total_orders mismatch: " << name_a << "=" << a.total_orders
            << " vs " << name_b << "=" << b.total_orders;
        return oss.str();
    }
    if (a.bid_total_qty != b.bid_total_qty) {
        oss << "bid_total_qty mismatch: " << name_a << "=" << a.bid_total_qty
            << " vs " << name_b << "=" << b.bid_total_qty;
        return oss.str();
    }
    if (a.ask_total_qty != b.ask_total_qty) {
        oss << "ask_total_qty mismatch: " << name_a << "=" << a.ask_total_qty
            << " vs " << name_b << "=" << b.ask_total_qty;
        return oss.str();
    }

    auto diff_side = [&](const std::vector<LevelSnapshot>& sa,
                         const std::vector<LevelSnapshot>& sb,
                         const char* side_name) -> std::string {
        if (sa.size() != sb.size()) {
            std::ostringstream s;
            s << side_name << " level count mismatch: " << name_a << "=" << sa.size()
              << " vs " << name_b << "=" << sb.size();
            return s.str();
        }
        for (size_t i = 0; i < sa.size(); ++i) {
            if (sa[i].price != sb[i].price || sa[i].total_qty != sb[i].total_qty) {
                std::ostringstream s;
                s << side_name << " level[" << i << "] mismatch: "
                  << name_a << "=(" << sa[i].price << "," << sa[i].total_qty << ")"
                  << " vs " << name_b << "=(" << sb[i].price << "," << sb[i].total_qty << ")";
                return s.str();
            }
            if (sa[i].orders.size() != sb[i].orders.size()) {
                std::ostringstream s;
                s << side_name << " level price=" << sa[i].price << " order count mismatch: "
                  << name_a << "=" << sa[i].orders.size()
                  << " vs " << name_b << "=" << sb[i].orders.size();
                return s.str();
            }
            for (size_t j = 0; j < sa[i].orders.size(); ++j) {
                if (sa[i].orders[j] != sb[i].orders[j]) {
                    std::ostringstream s;
                    s << side_name << " level price=" << sa[i].price
                      << " FIFO order[" << j << "] mismatch: "
                      << name_a << "=(id=" << sa[i].orders[j].id
                      << ",qty=" << sa[i].orders[j].qty << ")"
                      << " vs " << name_b << "=(id=" << sb[i].orders[j].id
                      << ",qty=" << sb[i].orders[j].qty << ")";
                    return s.str();
                }
            }
        }
        return {};
    };

    if (auto d = diff_side(a.bids, b.bids, "BID"); !d.empty()) return d;
    if (auto d = diff_side(a.asks, b.asks, "ASK"); !d.empty()) return d;
    return {};
}

} // namespace lob

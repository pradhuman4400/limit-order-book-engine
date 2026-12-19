#pragma once

#include "invariants.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lob {

// Deterministic synthetic L3 order-flow generator mimicking equities/futures microstructure:
//   - Tracks live resting orders so cancels and modifies target realistic live IDs.
//   - Random-walks a reference mid-price inside a configurable tick band.
//   - Limit placements cluster near the touch (tight spread) with heavy-tailed depth.
//   - Includes GTC Limit, Market, IOC, FOK, Cancel, Modify-Down, Modify-Up, and Reprice.
struct GeneratorConfig {
    size_t   num_commands   = 200'000;
    size_t   warmup_resting = 5'000;
    Price    base_price     = 10'000;   // e.g. $100.00 in $0.01 ticks
    Price    initial_mid    = 42'768;   // Inside [10000, 75535] for 65536-tick FlatTick book
    Price    min_price      = 10'500;
    Price    max_price      = 75'000;
    Price    level_spread   = 100;      // Typical half-depth in ticks around mid
    uint64_t seed           = 0xC0FFEE42ULL;

    // Event mix probabilities (summing to 1.0)
    double p_add_limit  = 0.44;
    double p_cancel     = 0.30;
    double p_modify     = 0.14;  // Split across qty-down, qty-up, reprice
    double p_market     = 0.05;
    double p_ioc        = 0.04;
    double p_fok        = 0.03;

    Quantity min_qty    = 1;
    Quantity max_qty    = 500;
    bool     emit_random_invalid = false;  // Useful for testing rejection paths
};

[[nodiscard]] inline std::vector<OrderCommand> generate_l3_flow(const GeneratorConfig& cfg) {
    struct LiveOrder {
        OrderId  id;
        Side     side;
        Price    price;
        Quantity qty;
    };

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> coin(0, 1);
    std::uniform_int_distribution<Quantity> qty_dist(cfg.min_qty, cfg.max_qty);
    std::uniform_int_distribution<int> mid_step(-1, 1);

    // Clustered offset near touch: |N(0, sigma)| + exponential tail
    const double sigma = std::max(2.0, static_cast<double>(cfg.level_spread) * 0.25);
    std::normal_distribution<double> near_dist(0.0, sigma);

    std::vector<OrderCommand> cmds;
    cmds.reserve(cfg.warmup_resting + cfg.num_commands);

    // Shadow tracking of likely-live orders (may become filled when crossing orders execute,
    // which naturally produces realistic OrderNotFound cancels just like real feeds!).
    std::vector<LiveOrder> live;
    live.reserve(cfg.warmup_resting + cfg.num_commands / 2);

    OrderId next_id = 1;
    uint64_t ts = 1'000'000ULL;
    Price mid = cfg.initial_mid;

    auto clamp_price = [&](Price p) -> Price {
        return std::clamp(p, cfg.min_price, cfg.max_price);
    };

    auto pick_limit_price = [&](Side side, bool allow_cross) -> Price {
        const Price offset = static_cast<Price>(
            std::min(static_cast<double>(cfg.level_spread), std::abs(near_dist(rng))));
        if (allow_cross) {
            const Price cross = static_cast<Price>(1 + (rng() % 3));
            return clamp_price(side == Side::Buy ? (mid + cross) : (mid - cross));
        }
        return clamp_price(side == Side::Buy ? (mid - 1 - offset) : (mid + 1 + offset));
    };

    // 1. Seed resting book on both sides.
    for (size_t i = 0; i < cfg.warmup_resting; ++i) {
        const Side side = (i % 2 == 0) ? Side::Buy : Side::Sell;
        const Price p = pick_limit_price(side, false);
        const Quantity q = qty_dist(rng);
        const OrderId id = next_id++;
        ts += 100;
        cmds.push_back(OrderCommand{id, p, q, CmdType::Add, side,
                                    OrderType::Limit, TimeInForce::GTC, ts});
        live.push_back(LiveOrder{id, side, p, q});
    }

    const double c_add    = cfg.p_add_limit;
    const double c_cancel = c_add + cfg.p_cancel;
    const double c_mod    = c_cancel + cfg.p_modify;
    const double c_mkt    = c_mod + cfg.p_market;
    const double c_ioc    = c_mkt + cfg.p_ioc;

    // 2. Main L3 event stream.
    for (size_t i = 0; i < cfg.num_commands; ++i) {
        ts += 50 + (rng() % 200);
        if ((rng() & 31) == 0) {
            mid = clamp_price(mid + mid_step(rng));
            // Keep mid away from hard boundaries so both sides stay balanced.
            if (mid < cfg.min_price + cfg.level_spread + 10) mid = cfg.min_price + cfg.level_spread + 10;
            if (mid > cfg.max_price - cfg.level_spread - 10) mid = cfg.max_price - cfg.level_spread - 10;
        }

        const double r = uni01(rng);

        if (cfg.emit_random_invalid && (rng() & 255) == 0) {
            const int kind = static_cast<int>(rng() % 4);
            if (kind == 0) {
                // Zero qty add
                cmds.push_back(OrderCommand{next_id++, mid, 0, CmdType::Add,
                                            Side::Buy, OrderType::Limit, TimeInForce::GTC, ts});
            } else if (kind == 1) {
                // Cancel non-existent ID
                cmds.push_back(OrderCommand{999'999'999ULL + (rng() % 1000), 0, 0,
                                            CmdType::Cancel, Side::Buy,
                                            OrderType::Limit, TimeInForce::GTC, ts});
            } else if (kind == 2 && !live.empty()) {
                // Duplicate ID
                const auto& existing = live[rng() % live.size()];
                cmds.push_back(OrderCommand{existing.id, mid, 10, CmdType::Add,
                                            Side::Buy, OrderType::Limit, TimeInForce::GTC, ts});
            } else {
                // Modify unknown ID
                cmds.push_back(OrderCommand{888'888'888ULL + (rng() % 1000), mid, 50,
                                            CmdType::Modify, Side::Sell,
                                            OrderType::Limit, TimeInForce::GTC, ts});
            }
            continue;
        }

        if (r < c_add || live.empty()) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const bool cross = (uni01(rng) < 0.08);
            const Price p = pick_limit_price(side, cross);
            const Quantity q = qty_dist(rng);
            const OrderId id = next_id++;
            cmds.push_back(OrderCommand{id, p, q, CmdType::Add, side,
                                        OrderType::Limit, TimeInForce::GTC, ts});
            live.push_back(LiveOrder{id, side, p, q});
        } else if (r < c_cancel) {
            const size_t idx = rng() % live.size();
            const LiveOrder victim = live[idx];
            live[idx] = live.back();
            live.pop_back();
            cmds.push_back(OrderCommand{victim.id, 0, 0, CmdType::Cancel, victim.side,
                                        OrderType::Limit, TimeInForce::GTC, ts});
        } else if (r < c_mod) {
            const size_t idx = rng() % live.size();
            LiveOrder& target = live[idx];
            const int mod_kind = static_cast<int>(rng() % 10);
            if (mod_kind < 4) {
                // Reduce qty (keeps queue priority!)
                const Quantity new_q = std::max<Quantity>(1, target.qty / 2);
                target.qty = new_q;
                cmds.push_back(OrderCommand{target.id, target.price, new_q, CmdType::Modify,
                                            target.side, OrderType::Limit, TimeInForce::GTC, ts});
            } else if (mod_kind < 7) {
                // Increase qty (loses queue priority!)
                const Quantity new_q = target.qty + 1 + static_cast<Quantity>(rng() % 200);
                target.qty = new_q;
                cmds.push_back(OrderCommand{target.id, target.price, new_q, CmdType::Modify,
                                            target.side, OrderType::Limit, TimeInForce::GTC, ts});
            } else if (mod_kind < 9) {
                // Reprice (loses queue priority, may cross!)
                const bool cross = (uni01(rng) < 0.15);
                const Price new_p = pick_limit_price(target.side, cross);
                const Quantity new_q = qty_dist(rng);
                target.price = new_p;
                target.qty   = new_q;
                cmds.push_back(OrderCommand{target.id, new_p, new_q, CmdType::Modify,
                                            target.side, OrderType::Limit, TimeInForce::GTC, ts});
            } else {
                // Modify to qty 0 (behaves as Cancel)
                const LiveOrder victim = target;
                live[idx] = live.back();
                live.pop_back();
                cmds.push_back(OrderCommand{victim.id, victim.price, 0, CmdType::Modify,
                                            victim.side, OrderType::Limit, TimeInForce::GTC, ts});
            }
        } else if (r < c_mkt) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Quantity q = std::max<Quantity>(1, qty_dist(rng) * 2);
            cmds.push_back(OrderCommand{next_id++, 0, q, CmdType::Add, side,
                                        OrderType::Market, TimeInForce::IOC, ts});
        } else if (r < c_ioc) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Price p = pick_limit_price(side, true);
            const Quantity q = qty_dist(rng) * 2;
            cmds.push_back(OrderCommand{next_id++, p, q, CmdType::Add, side,
                                        OrderType::Limit, TimeInForce::IOC, ts});
        } else {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Price p = pick_limit_price(side, true);
            const Quantity q = qty_dist(rng) * 2;
            cmds.push_back(OrderCommand{next_id++, p, q, CmdType::Add, side,
                                        OrderType::Limit, TimeInForce::FOK, ts});
        }
    }

    return cmds;
}

// Writes commands as a human-readable CSV L3 event trace.
// Columns: timestamp,cmd,order_id,side,order_type,tif,price,qty
inline void write_l3_csv(const std::string& path, const std::vector<OrderCommand>& cmds) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output CSV: " + path);
    }
    out << "timestamp,cmd,order_id,side,order_type,tif,price,qty\n";
    for (const auto& c : cmds) {
        const char* cmd_s = (c.cmd_type == CmdType::Add) ? "ADD"
                          : (c.cmd_type == CmdType::Cancel) ? "CANCEL" : "MODIFY";
        const char* side_s = (c.side == Side::Buy) ? "BUY" : "SELL";
        const char* type_s = (c.order_type == OrderType::Limit) ? "LIMIT" : "MARKET";
        const char* tif_s  = (c.tif == TimeInForce::GTC) ? "GTC"
                           : (c.tif == TimeInForce::IOC) ? "IOC" : "FOK";
        out << c.timestamp << ',' << cmd_s << ',' << c.order_id << ','
            << side_s << ',' << type_s << ',' << tif_s << ','
            << c.price << ',' << c.qty << '\n';
    }
}

[[nodiscard]] inline std::vector<OrderCommand> read_l3_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open input CSV: " + path);
    }
    std::vector<OrderCommand> cmds;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (first && line.rfind("timestamp,", 0) == 0) {
            first = false;
            continue;
        }
        first = false;

        std::stringstream ss(line);
        std::string tok;
        OrderCommand c{};

        std::getline(ss, tok, ','); c.timestamp = std::stoull(tok);
        std::getline(ss, tok, ',');
        if (tok == "ADD") c.cmd_type = CmdType::Add;
        else if (tok == "CANCEL") c.cmd_type = CmdType::Cancel;
        else if (tok == "MODIFY") c.cmd_type = CmdType::Modify;
        else throw std::runtime_error("Unknown cmd in CSV: " + tok);

        std::getline(ss, tok, ','); c.order_id = std::stoull(tok);

        std::getline(ss, tok, ',');
        if (tok == "BUY") c.side = Side::Buy;
        else if (tok == "SELL") c.side = Side::Sell;
        else throw std::runtime_error("Unknown side in CSV: " + tok);

        std::getline(ss, tok, ',');
        if (tok == "LIMIT") c.order_type = OrderType::Limit;
        else if (tok == "MARKET") c.order_type = OrderType::Market;
        else throw std::runtime_error("Unknown order_type in CSV: " + tok);

        std::getline(ss, tok, ',');
        if (tok == "GTC") c.tif = TimeInForce::GTC;
        else if (tok == "IOC") c.tif = TimeInForce::IOC;
        else if (tok == "FOK") c.tif = TimeInForce::FOK;
        else throw std::runtime_error("Unknown tif in CSV: " + tok);

        std::getline(ss, tok, ','); c.price = std::stoll(tok);
        std::getline(ss, tok, ','); c.qty   = static_cast<Quantity>(std::stoul(tok));
        cmds.push_back(c);
    }
    return cmds;
}

} // namespace lob

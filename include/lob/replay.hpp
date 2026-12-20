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

[[nodiscard]] inline OrderCommand make_order_cmd(OrderId id,
                                                 Price price,
                                                 Quantity qty,
                                                 CmdType cmd_type,
                                                 Side side,
                                                 OrderType order_type = OrderType::Limit,
                                                 TimeInForce tif = TimeInForce::GTC,
                                                 uint64_t timestamp = 0,
                                                 uint32_t trader_id = 0,
                                                 StpPolicy stp = StpPolicy::None) noexcept {
    OrderCommand c{};
    c.order_id   = id;
    c.price      = price;
    c.timestamp  = timestamp;
    c.qty        = qty;
    c.trader_id  = trader_id;
    c.cmd_type   = cmd_type;
    c.side       = side;
    c.order_type = order_type;
    c.tif        = tif;
    c.stp        = stp;
    return c;
}

// Deterministic synthetic L3 order-flow generator mimicking equities/futures microstructure:
//   - Tracks live resting orders so cancels and modifies target realistic live IDs.
//   - Random-walks a reference mid-price inside a configurable tick band.
//   - Limit placements cluster near the touch (tight spread) with heavy-tailed depth.
//   - Includes GTC Limit, Market, IOC, FOK, Cancel, Modify-Down, Modify-Up, Reprice,
//     and optional trader_id + STP policies.
struct GeneratorConfig {
    size_t    num_commands   = 200'000;
    size_t    warmup_resting = 5'000;
    Price     base_price     = 10'000;
    Price     initial_mid    = 42'768;
    Price     min_price      = 10'500;
    Price     max_price      = 75'000;
    Price     level_spread   = 100;
    uint64_t  seed           = 0xC0FFEE42ULL;

    double    p_add_limit    = 0.44;
    double    p_cancel       = 0.30;
    double    p_modify       = 0.14;
    double    p_market       = 0.05;
    double    p_ioc          = 0.04;
    double    p_fok          = 0.03;

    Quantity  min_qty        = 1;
    Quantity  max_qty        = 500;
    bool      emit_random_invalid = false;

    // Set num_traders > 0 to assign trader_ids in [1..num_traders] with STP policies.
    uint32_t  num_traders    = 0;
};

[[nodiscard]] inline std::vector<OrderCommand> generate_l3_flow(const GeneratorConfig& cfg) {
    struct LiveOrder {
        OrderId   id;
        Side      side;
        Price     price;
        Quantity  qty;
        uint32_t  trader_id;
        StpPolicy stp;
    };

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> coin(0, 1);
    std::uniform_int_distribution<Quantity> qty_dist(cfg.min_qty, cfg.max_qty);
    std::uniform_int_distribution<int> mid_step(-1, 1);

    const double sigma = std::max(2.0, static_cast<double>(cfg.level_spread) * 0.25);
    std::normal_distribution<double> near_dist(0.0, sigma);

    auto pick_trader = [&]() -> uint32_t {
        if (cfg.num_traders == 0) return 0;
        return 1U + static_cast<uint32_t>(rng() % cfg.num_traders);
    };
    auto pick_stp = [&](uint32_t tid) -> StpPolicy {
        if (tid == 0) return StpPolicy::None;
        return static_cast<StpPolicy>(rng() % 4);
    };

    std::vector<OrderCommand> cmds;
    cmds.reserve(cfg.warmup_resting + cfg.num_commands);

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

    for (size_t i = 0; i < cfg.warmup_resting; ++i) {
        const Side side = (i % 2 == 0) ? Side::Buy : Side::Sell;
        const Price p = pick_limit_price(side, false);
        const Quantity q = qty_dist(rng);
        const OrderId id = next_id++;
        const uint32_t tid = pick_trader();
        const StpPolicy stp = pick_stp(tid);
        ts += 100;
        cmds.push_back(make_order_cmd(id, p, q, CmdType::Add, side,
                                      OrderType::Limit, TimeInForce::GTC, ts, tid, stp));
        live.push_back(LiveOrder{id, side, p, q, tid, stp});
    }

    const double c_add    = cfg.p_add_limit;
    const double c_cancel = c_add + cfg.p_cancel;
    const double c_mod    = c_cancel + cfg.p_modify;
    const double c_mkt    = c_mod + cfg.p_market;
    const double c_ioc    = c_mkt + cfg.p_ioc;

    for (size_t i = 0; i < cfg.num_commands; ++i) {
        ts += 50 + (rng() % 200);
        if ((rng() & 31) == 0) {
            mid = clamp_price(mid + mid_step(rng));
            if (mid < cfg.min_price + cfg.level_spread + 10) mid = cfg.min_price + cfg.level_spread + 10;
            if (mid > cfg.max_price - cfg.level_spread - 10) mid = cfg.max_price - cfg.level_spread - 10;
        }

        const double r = uni01(rng);

        if (cfg.emit_random_invalid && (rng() & 255) == 0) {
            const int kind = static_cast<int>(rng() % 4);
            if (kind == 0) {
                cmds.push_back(make_order_cmd(next_id++, mid, 0, CmdType::Add,
                                              Side::Buy, OrderType::Limit, TimeInForce::GTC, ts));
            } else if (kind == 1) {
                cmds.push_back(make_order_cmd(999'999'999ULL + (rng() % 1000), 0, 0,
                                              CmdType::Cancel, Side::Buy,
                                              OrderType::Limit, TimeInForce::GTC, ts));
            } else if (kind == 2 && !live.empty()) {
                const auto& existing = live[rng() % live.size()];
                cmds.push_back(make_order_cmd(existing.id, mid, 10, CmdType::Add,
                                              Side::Buy, OrderType::Limit, TimeInForce::GTC, ts));
            } else {
                cmds.push_back(make_order_cmd(888'888'888ULL + (rng() % 1000), mid, 50,
                                              CmdType::Modify, Side::Sell,
                                              OrderType::Limit, TimeInForce::GTC, ts));
            }
            continue;
        }

        if (r < c_add || live.empty()) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const bool cross = (uni01(rng) < 0.08);
            const Price p = pick_limit_price(side, cross);
            const Quantity q = qty_dist(rng);
            const OrderId id = next_id++;
            const uint32_t tid = pick_trader();
            const StpPolicy stp = pick_stp(tid);
            cmds.push_back(make_order_cmd(id, p, q, CmdType::Add, side,
                                          OrderType::Limit, TimeInForce::GTC, ts, tid, stp));
            live.push_back(LiveOrder{id, side, p, q, tid, stp});
        } else if (r < c_cancel) {
            const size_t idx = rng() % live.size();
            const LiveOrder victim = live[idx];
            live[idx] = live.back();
            live.pop_back();
            cmds.push_back(make_order_cmd(victim.id, 0, 0, CmdType::Cancel, victim.side,
                                          OrderType::Limit, TimeInForce::GTC, ts));
        } else if (r < c_mod) {
            const size_t idx = rng() % live.size();
            LiveOrder& target = live[idx];
            const int mod_kind = static_cast<int>(rng() % 10);
            if (mod_kind < 4) {
                const Quantity new_q = std::max<Quantity>(1, target.qty / 2);
                target.qty = new_q;
                cmds.push_back(make_order_cmd(target.id, target.price, new_q, CmdType::Modify,
                                              target.side, OrderType::Limit, TimeInForce::GTC, ts));
            } else if (mod_kind < 7) {
                const Quantity new_q = target.qty + 1 + static_cast<Quantity>(rng() % 200);
                target.qty = new_q;
                cmds.push_back(make_order_cmd(target.id, target.price, new_q, CmdType::Modify,
                                              target.side, OrderType::Limit, TimeInForce::GTC, ts));
            } else if (mod_kind < 9) {
                const bool cross = (uni01(rng) < 0.15);
                const Price new_p = pick_limit_price(target.side, cross);
                const Quantity new_q = qty_dist(rng);
                target.price = new_p;
                target.qty   = new_q;
                cmds.push_back(make_order_cmd(target.id, new_p, new_q, CmdType::Modify,
                                              target.side, OrderType::Limit, TimeInForce::GTC, ts));
            } else {
                const LiveOrder victim = target;
                live[idx] = live.back();
                live.pop_back();
                cmds.push_back(make_order_cmd(victim.id, victim.price, 0, CmdType::Modify,
                                              victim.side, OrderType::Limit, TimeInForce::GTC, ts));
            }
        } else if (r < c_mkt) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Quantity q = std::max<Quantity>(1, qty_dist(rng) * 2);
            const uint32_t tid = pick_trader();
            const StpPolicy stp = pick_stp(tid);
            cmds.push_back(make_order_cmd(next_id++, 0, q, CmdType::Add, side,
                                          OrderType::Market, TimeInForce::IOC, ts, tid, stp));
        } else if (r < c_ioc) {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Price p = pick_limit_price(side, true);
            const Quantity q = qty_dist(rng) * 2;
            const uint32_t tid = pick_trader();
            const StpPolicy stp = pick_stp(tid);
            cmds.push_back(make_order_cmd(next_id++, p, q, CmdType::Add, side,
                                          OrderType::Limit, TimeInForce::IOC, ts, tid, stp));
        } else {
            const Side side = coin(rng) == 0 ? Side::Buy : Side::Sell;
            const Price p = pick_limit_price(side, true);
            const Quantity q = qty_dist(rng) * 2;
            const uint32_t tid = pick_trader();
            const StpPolicy stp = pick_stp(tid);
            cmds.push_back(make_order_cmd(next_id++, p, q, CmdType::Add, side,
                                          OrderType::Limit, TimeInForce::FOK, ts, tid, stp));
        }
    }

    return cmds;
}

// Writes commands as a human-readable CSV L3 event trace.
// Columns: timestamp,cmd,order_id,side,order_type,tif,price,qty[,trader_id,stp]
inline void write_l3_csv(const std::string& path, const std::vector<OrderCommand>& cmds) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output CSV: " + path);
    }
    out << "timestamp,cmd,order_id,side,order_type,tif,price,qty,trader_id,stp\n";
    for (const auto& c : cmds) {
        const char* cmd_s = (c.cmd_type == CmdType::Add) ? "ADD"
                          : (c.cmd_type == CmdType::Cancel) ? "CANCEL" : "MODIFY";
        const char* side_s = (c.side == Side::Buy) ? "BUY" : "SELL";
        const char* type_s = (c.order_type == OrderType::Limit) ? "LIMIT" : "MARKET";
        const char* tif_s  = (c.tif == TimeInForce::GTC) ? "GTC"
                           : (c.tif == TimeInForce::IOC) ? "IOC" : "FOK";
        out << c.timestamp << ',' << cmd_s << ',' << c.order_id << ','
            << side_s << ',' << type_s << ',' << tif_s << ','
            << c.price << ',' << c.qty << ','
            << c.trader_id << ',' << static_cast<unsigned>(c.stp) << '\n';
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
        if (std::getline(ss, tok, ',') && !tok.empty()) {
            c.trader_id = static_cast<uint32_t>(std::stoul(tok));
        }
        if (std::getline(ss, tok, ',') && !tok.empty()) {
            c.stp = static_cast<StpPolicy>(std::stoul(tok));
        }
        cmds.push_back(c);
    }
    return cmds;
}

} // namespace lob

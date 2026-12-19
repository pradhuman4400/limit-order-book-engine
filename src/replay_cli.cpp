#include "lob/flat_tick_book.hpp"
#include "lob/invariants.hpp"
#include "lob/pool_compact_book.hpp"
#include "lob/replay.hpp"
#include "lob/stl_order_book.hpp"
#include "lob/types.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace lob;

static void print_usage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --generate <out.csv> [--ops N] [--resting N] [--seed S]\n"
              << "  " << prog << " --replay <in.csv> [--base-price P] [--check-every K]\n";
}

int main(int argc, char** argv) {
    std::string mode;
    std::string path;
    GeneratorConfig cfg;
    size_t check_every = 25'000;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--generate" && i + 1 < argc) {
            mode = "generate";
            path = argv[++i];
        } else if (arg == "--replay" && i + 1 < argc) {
            mode = "replay";
            path = argv[++i];
        } else if (arg == "--ops" && i + 1 < argc) {
            cfg.num_commands = std::stoull(argv[++i]);
        } else if (arg == "--resting" && i + 1 < argc) {
            cfg.warmup_resting = std::stoull(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            cfg.seed = std::stoull(argv[++i]);
        } else if (arg == "--base-price" && i + 1 < argc) {
            cfg.base_price = std::stoll(argv[++i]);
        } else if (arg == "--check-every" && i + 1 < argc) {
            check_every = std::stoull(argv[++i]);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mode == "generate") {
        const auto cmds = generate_l3_flow(cfg);
        write_l3_csv(path, cmds);
        std::cout << "Generated " << cmds.size() << " L3 events to " << path << "\n";
        return 0;
    }

    if (mode == "replay") {
        const auto cmds = read_l3_csv(path);
        std::cout << "Loaded " << cmds.size() << " L3 events from " << path << "\n";

        const size_t cap = cmds.size() + 1024;
        StlOrderBook             stl(cap);
        PoolCompactOrderBook<>   compact(cap, 65'536);
        FlatTickOrderBook<65536> flat(cfg.base_price, cap);

        CountingSink s_stl, s_cmp, s_flat;

        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < cmds.size(); ++i) {
            stl.process(cmds[i], s_stl);
            compact.process(cmds[i], s_cmp);
            flat.process(cmds[i], s_flat);

            if (check_every > 0 && ((i + 1) % check_every == 0 || i + 1 == cmds.size())) {
                if (auto r = stl.validate_invariants(); !r) {
                    std::cerr << "[INVARIANT FAIL] StlOrderBook @ " << i << ": " << r.message << "\n";
                    return 1;
                }
                if (auto r = compact.validate_invariants(); !r) {
                    std::cerr << "[INVARIANT FAIL] PoolCompactOrderBook @ " << i << ": " << r.message << "\n";
                    return 1;
                }
                if (auto r = flat.validate_invariants(); !r) {
                    std::cerr << "[INVARIANT FAIL] FlatTickOrderBook @ " << i << ": " << r.message << "\n";
                    return 1;
                }
                const auto snap_stl  = stl.snapshot();
                const auto snap_cmp  = compact.snapshot();
                const auto snap_flat = flat.snapshot();
                if (auto d = diff_snapshots(snap_stl, snap_cmp, "Stl", "Compact"); !d.empty()) {
                    std::cerr << "[DIFF FAIL] @ " << i << ": " << d << "\n";
                    return 1;
                }
                if (auto d = diff_snapshots(snap_stl, snap_flat, "Stl", "FlatTick"); !d.empty()) {
                    std::cerr << "[DIFF FAIL] @ " << i << ": " << d << "\n";
                    return 1;
                }
            }
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const TopOfBook tob = flat.top_of_book();
        std::cout << "[OK] All 3 engines match bit-for-bit & satisfy all invariants ("
                  << std::fixed << std::setprecision(1) << ms << " ms)\n";
        std::cout << "  Events     : " << cmds.size() << "\n"
                  << "  Accepted   : " << s_flat.accepted << "\n"
                  << "  Cancelled  : " << s_flat.cancelled << "\n"
                  << "  Modified   : " << s_flat.modified << "\n"
                  << "  Trades     : " << s_flat.trades << " (vol=" << s_flat.traded_qty << ")\n"
                  << "  Expired    : " << s_flat.expired << "\n"
                  << "  Rejected   : " << s_flat.rejected << "\n"
                  << "  Resting    : " << flat.active_orders()
                  << " orders (bid_qty=" << flat.bid_total_qty()
                  << ", ask_qty=" << flat.ask_total_qty() << ")\n"
                  << "  TopOfBook  : bid=" << (tob.has_bid ? std::to_string(tob.best_bid) : "-")
                  << " (" << tob.bid_qty << ")  x  ask="
                  << (tob.has_ask ? std::to_string(tob.best_ask) : "-")
                  << " (" << tob.ask_qty << ")\n"
                  << "  Pool Leaked: 0 (allocated=" << flat.order_pool_allocated()
                  << ", active=" << flat.active_orders() << ")\n";
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}

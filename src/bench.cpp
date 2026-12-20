#include "lob/flat_tick_book.hpp"
#include "lob/order_map.hpp"
#include "lob/pool_compact_book.hpp"
#include "lob/replay.hpp"
#include "lob/spsc_ring_buffer.hpp"
#include "lob/stl_order_book.hpp"
#include "lob/timing.hpp"
#include "lob/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace lob;

namespace {

enum class OpTag : uint8_t {
    AddRest       = 0,
    Cancel        = 1,
    ModifyDown    = 2,
    ModifyUpReprc = 3,
    Match         = 4,
    Count         = 5
};

const char* op_tag_name(OpTag t) {
    switch (t) {
        case OpTag::AddRest:       return "Add (Limit)";
        case OpTag::Cancel:        return "Cancel";
        case OpTag::ModifyDown:    return "Modify (Down)";
        case OpTag::ModifyUpReprc: return "Modify (Up/Px)";
        case OpTag::Match:         return "Match (Cross)";
        case OpTag::Count:         return "";
    }
    return "";
}

struct TaggedWorkload {
    std::vector<OrderCommand> warmup_cmds;
    std::vector<OrderCommand> bench_cmds;
    std::vector<OpTag>        bench_tags;
    Price                     base_price = 10'000;
    OrderId                   max_id     = 0;
    size_t                    max_live   = 0;
};

TaggedWorkload build_tagged_workload(size_t resting_orders,
                                     size_t bench_ops,
                                     Price level_spread,
                                     uint64_t seed = 0xBEEF2026ULL) {
    struct Live {
        OrderId  id;
        Side     side;
        Price    price;
        Quantity qty;
    };

    TaggedWorkload wl;
    wl.base_price = 10'000;
    const Price min_price = 12'000;
    const Price max_price = 73'000;
    Price mid = 42'500;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<Quantity> qty_dist(10, 500);
    std::uniform_int_distribution<int> step(-1, 1);

    const double sigma = std::max(2.0, static_cast<double>(level_spread) * 0.40);
    std::normal_distribution<double> depth_dist(0.0, sigma);

    auto pick_price = [&](Side side, bool cross) -> Price {
        if (cross) {
            const Price c = static_cast<Price>(1 + (rng() % 3));
            return std::clamp(side == Side::Buy ? (mid + c) : (mid - c), min_price, max_price);
        }
        const Price off = (uni(rng) < 0.7)
            ? static_cast<Price>(std::min(static_cast<double>(level_spread), std::abs(depth_dist(rng))))
            : static_cast<Price>(rng() % static_cast<uint64_t>(std::max<Price>(1, level_spread)));
        return std::clamp(side == Side::Buy ? (mid - 1 - off) : (mid + 1 + off), min_price, max_price);
    };

    std::vector<Live> live;
    live.reserve(resting_orders + bench_ops / 2);
    size_t peak_live = resting_orders;
    wl.warmup_cmds.reserve(resting_orders);
    wl.bench_cmds.reserve(bench_ops);
    wl.bench_tags.reserve(bench_ops);

    OrderId next_id = 1;
    uint64_t ts = 1;

    for (size_t i = 0; i < resting_orders; ++i) {
        const Side side = (i & 1) == 0 ? Side::Buy : Side::Sell;
        const Price p = pick_price(side, false);
        const Quantity q = qty_dist(rng);
        const OrderId id = next_id++;
        wl.warmup_cmds.push_back(make_order_cmd(id, p, q, CmdType::Add, side,
                                                OrderType::Limit, TimeInForce::GTC, ts++));
        live.push_back(Live{id, side, p, q});
    }

    for (size_t i = 0; i < bench_ops; ++i) {
        if ((rng() & 63) == 0) {
            mid = std::clamp(mid + step(rng),
                             min_price + level_spread + 20,
                             max_price - level_spread - 20);
        }

        const double r = uni(rng);
        if (r < 0.42 || live.empty()) {
            const Side side = (rng() & 1) == 0 ? Side::Buy : Side::Sell;
            const Price p = pick_price(side, false);
            const Quantity q = qty_dist(rng);
            const OrderId id = next_id++;
            wl.bench_cmds.push_back(make_order_cmd(id, p, q, CmdType::Add, side,
                                                   OrderType::Limit, TimeInForce::GTC, ts++));
            wl.bench_tags.push_back(OpTag::AddRest);
            live.push_back(Live{id, side, p, q});
            if (live.size() > peak_live) peak_live = live.size();
        } else if (r < 0.72) {
            const size_t idx = rng() % live.size();
            const Live v = live[idx];
            live[idx] = live.back();
            live.pop_back();
            wl.bench_cmds.push_back(make_order_cmd(v.id, 0, 0, CmdType::Cancel, v.side,
                                                   OrderType::Limit, TimeInForce::GTC, ts++));
            wl.bench_tags.push_back(OpTag::Cancel);
        } else if (r < 0.82) {
            const size_t idx = rng() % live.size();
            Live& t = live[idx];
            const Quantity new_q = std::max<Quantity>(1, t.qty > 1 ? t.qty - 1 - (rng() % (t.qty / 2 + 1)) : 1);
            t.qty = new_q;
            wl.bench_cmds.push_back(make_order_cmd(t.id, t.price, new_q, CmdType::Modify, t.side,
                                                   OrderType::Limit, TimeInForce::GTC, ts++));
            wl.bench_tags.push_back(OpTag::ModifyDown);
        } else if (r < 0.90) {
            const size_t idx = rng() % live.size();
            Live& t = live[idx];
            if ((rng() & 1) == 0) {
                const Quantity new_q = t.qty + 1 + static_cast<Quantity>(rng() % 100);
                t.qty = new_q;
                wl.bench_cmds.push_back(make_order_cmd(t.id, t.price, new_q, CmdType::Modify, t.side,
                                                       OrderType::Limit, TimeInForce::GTC, ts++));
            } else {
                const Price new_p = pick_price(t.side, false);
                const Quantity new_q = qty_dist(rng);
                t.price = new_p;
                t.qty   = new_q;
                wl.bench_cmds.push_back(make_order_cmd(t.id, new_p, new_q, CmdType::Modify, t.side,
                                                       OrderType::Limit, TimeInForce::GTC, ts++));
            }
            wl.bench_tags.push_back(OpTag::ModifyUpReprc);
        } else {
            const Side side = (rng() & 1) == 0 ? Side::Buy : Side::Sell;
            const Quantity q = qty_dist(rng) * 2;
            const OrderId id = next_id++;
            if ((rng() & 1) == 0) {
                const Price p = pick_price(side, true);
                wl.bench_cmds.push_back(make_order_cmd(id, p, q, CmdType::Add, side,
                                                       OrderType::Limit, TimeInForce::IOC, ts++));
            } else {
                wl.bench_cmds.push_back(make_order_cmd(id, 0, q, CmdType::Add, side,
                                                       OrderType::Market, TimeInForce::IOC, ts++));
            }
            wl.bench_tags.push_back(OpTag::Match);
        }
    }

    wl.max_id   = next_id + 16;
    wl.max_live = std::max<size_t>(65'536, peak_live + 4096);
    return wl;
}

struct EngineBenchResult {
    std::string  name;
    double       throughput_mops = 0.0;
    double       avg_ns_per_op   = 0.0;
    LatencyStats mixed;
    LatencyStats per_op[static_cast<size_t>(OpTag::Count)];
    size_t       final_orders = 0;
    uint64_t     trades       = 0;
};

template <typename Book>
EngineBenchResult run_engine_bench(const std::string& label,
                                   Book& book,
                                   const TaggedWorkload& wl,
                                   const CpuInfo& cpu,
                                   bool prefault_book) {
    EngineBenchResult res;
    res.name = label;

    book.clear();
    if constexpr (requires { book.prefault(); }) {
        if (prefault_book) book.prefault();
    }
    CountingSink sink;
    for (const auto& c : wl.warmup_cmds) book.process(c, sink);

    sink.reset();
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& c : wl.bench_cmds) {
        book.process(c, sink);
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(sink.total_events);
    do_not_optimize(sink.traded_qty);

    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double ops = static_cast<double>(wl.bench_cmds.size());
    res.throughput_mops = (ops / elapsed_s) / 1e6;
    res.avg_ns_per_op   = (elapsed_s * 1e9) / ops;
    res.final_orders    = book.active_orders();
    res.trades          = sink.trades;

    book.clear();
    for (const auto& c : wl.warmup_cmds) book.process(c, NullSink{});

    std::vector<uint64_t> all_samples;
    all_samples.reserve(wl.bench_cmds.size());
    std::vector<uint64_t> tag_samples[static_cast<size_t>(OpTag::Count)];
    for (auto& v : tag_samples) v.reserve(wl.bench_cmds.size() / 2);

    CountingSink lat_sink;
    for (size_t i = 0; i < wl.bench_cmds.size(); ++i) {
        const uint64_t c0 = rdtsc_begin();
        book.process(wl.bench_cmds[i], lat_sink);
        const uint64_t c1 = rdtsc_end();
        const uint64_t delta = (c1 >= c0) ? (c1 - c0) : 0;
        all_samples.push_back(delta);
        tag_samples[static_cast<size_t>(wl.bench_tags[i])].push_back(delta);
    }
    do_not_optimize(lat_sink.total_events);

    res.mixed = compute_latency_stats(all_samples, cpu.ns_per_cycle);
    for (size_t k = 0; k < static_cast<size_t>(OpTag::Count); ++k) {
        res.per_op[k] = compute_latency_stats(tag_samples[k], cpu.ns_per_cycle);
    }
    return res;
}

void print_throughput_table(const std::vector<EngineBenchResult>& results) {
    const double base_mops = results.empty() ? 1.0 : results.front().throughput_mops;
    std::cout << "\n=== Sustained Throughput & Mixed-L3 Tail Latency (Isolated Matching Engine) ===\n";
    std::cout << std::left << std::setw(34) << "Engine"
              << std::right
              << std::setw(11) << "M ops/s"
              << std::setw(9)  << "Speedup"
              << std::setw(9)  << "ns/op"
              << std::setw(9)  << "P50(ns)"
              << std::setw(9)  << "P99(ns)"
              << std::setw(10) << "P99.9(ns)"
              << std::setw(11) << "Max(us)"
              << "\n";
    std::cout << std::string(102, '-') << "\n";
    std::cout << std::fixed;
    for (const auto& r : results) {
        std::cout << std::left << std::setw(34) << r.name
                  << std::right
                  << std::setw(11) << std::setprecision(2) << r.throughput_mops
                  << std::setw(8)  << std::setprecision(2) << (r.throughput_mops / base_mops) << "x"
                  << std::setw(9)  << std::setprecision(1) << r.avg_ns_per_op
                  << std::setw(9)  << std::setprecision(1) << r.mixed.p50_ns
                  << std::setw(9)  << std::setprecision(1) << r.mixed.p99_ns
                  << std::setw(10) << std::setprecision(1) << r.mixed.p999_ns
                  << std::setw(11) << std::setprecision(2) << (r.mixed.max_ns / 1000.0)
                  << "\n";
    }
}

void print_per_op_table(const std::vector<EngineBenchResult>& results) {
    std::cout << "\n=== Per-Operation rdtsc Latency Breakdown (ns: P50 / P99 / P99.9) ===\n";
    for (size_t k = 0; k < static_cast<size_t>(OpTag::Count); ++k) {
        std::cout << "\n  Op: " << op_tag_name(static_cast<OpTag>(k))
                  << " (samples=" << results.front().per_op[k].count << ")\n";
        std::cout << "  " << std::left << std::setw(32) << "Engine"
                  << std::right
                  << std::setw(10) << "P50(ns)"
                  << std::setw(10) << "P99(ns)"
                  << std::setw(11) << "P99.9(ns)"
                  << std::setw(10) << "P50(cy)"
                  << std::setw(10) << "P99(cy)"
                  << std::setw(11) << "P99.9(cy)"
                  << "\n";
        std::cout << "  " << std::string(94, '-') << "\n";
        std::cout << std::fixed;
        for (const auto& r : results) {
            const LatencyStats& s = r.per_op[k];
            std::cout << "  " << std::left << std::setw(32) << r.name
                      << std::right
                      << std::setw(10) << std::setprecision(1) << s.p50_ns
                      << std::setw(10) << std::setprecision(1) << s.p99_ns
                      << std::setw(11) << std::setprecision(1) << s.p999_ns
                      << std::setw(10) << s.p50_cy
                      << std::setw(10) << s.p99_cy
                      << std::setw(11) << s.p999_cy
                      << "\n";
        }
    }
}

void run_level_scaling_sweep(const CpuInfo& cpu) {
    std::cout << "\n=== Price-Level Depth Scaling Sweep (std::map vs PoolCompact vs FlatTick<Swiss>) ===\n";
    std::cout << std::left << std::setw(10) << "Levels"
              << std::right
              << std::setw(14) << "STL(M/s)"
              << std::setw(16) << "Compact(M/s)"
              << std::setw(16) << "FlatSwiss(M/s)"
              << std::setw(16) << "Compact/STL"
              << std::setw(16) << "Flat/STL"
              << "\n";
    std::cout << std::string(88, '-') << "\n";

    const std::vector<Price> spreads = {16, 64, 256, 1024};
    for (Price spread : spreads) {
        const auto wl = build_tagged_workload(20'000, 200'000, spread, 0x1234ULL + spread);

        StlOrderBook stl(wl.max_live);
        PoolCompactOrderBook<SwissOrderMap> compact(wl.max_live, 65'536);
        FlatTickOrderBook<65536, SwissOrderMap> flat(wl.base_price, wl.max_live);

        auto r_stl  = run_engine_bench("STL", stl, wl, cpu, true);
        auto r_cmp  = run_engine_bench("Compact", compact, wl, cpu, true);
        auto r_flat = run_engine_bench("FlatSwiss", flat, wl, cpu, true);

        std::cout << std::fixed
                  << std::left << std::setw(10) << spread
                  << std::right
                  << std::setw(14) << std::setprecision(2) << r_stl.throughput_mops
                  << std::setw(16) << std::setprecision(2) << r_cmp.throughput_mops
                  << std::setw(16) << std::setprecision(2) << r_flat.throughput_mops
                  << std::setw(15) << std::setprecision(2) << (r_cmp.throughput_mops / r_stl.throughput_mops) << "x"
                  << std::setw(15) << std::setprecision(2) << (r_flat.throughput_mops / r_stl.throughput_mops) << "x"
                  << "\n";
    }
}

void run_spsc_pipeline_bench(const TaggedWorkload& wl, const CpuInfo& cpu) {
    std::cout << "\n=== End-to-End SpscSeqRingBuffer Pipeline (64B slots, 3 threads) ===\n";

    // Mode A: Uncongested 1-in-flight RTT (same producer-core TSC).
    {
        static SpscSeqRingBuffer<WireOrderMsg, 4096> in_ring;
        static SpscSeqRingBuffer<WireExecMsg, 8192>  out_ring;

        std::atomic<bool> stop_engine{false};
        std::atomic<uint64_t> completed_cmd_seq{0};
        FlatTickOrderBook<65536, SwissOrderMap> book(wl.base_price, wl.max_live);
        book.prefault();
        for (const auto& c : wl.warmup_cmds) book.process(c, NullSink{});

        std::vector<uint64_t> q2e_cy;
        std::vector<uint64_t> e2e_cy;
        const size_t ping_ops = std::min<size_t>(50'000, wl.bench_cmds.size());
        q2e_cy.reserve(ping_ops);
        e2e_cy.reserve(ping_ops);

        std::thread engine([&]() {
            pin_thread_to_core(1);
            WireOrderMsg in_msg{};
            uint64_t next_out = 1;
            uint64_t last_enq = 0;
            bool first_report_for_cmd = true;
            uint64_t q2e_delta = 0;

            auto sink = [&](const ExecReport& r) {
                WireExecMsg out{};
                out.seq         = next_out++;
                out.enqueue_tsc = last_enq;
                out.engine_tsc  = first_report_for_cmd ? q2e_delta : 0;
                out.report      = r;
                first_report_for_cmd = false;
                while (!out_ring.try_push(out)) cpu_relax();
            };

            while (true) {
                if (in_ring.try_pop(in_msg)) {
                    const uint64_t pop_tsc = rdtsc_now();
                    last_enq  = in_msg.enqueue_tsc;
                    q2e_delta = (pop_tsc >= in_msg.enqueue_tsc) ? (pop_tsc - in_msg.enqueue_tsc) : 0;
                    first_report_for_cmd = true;
                    book.process(in_msg.cmd, sink);
                    completed_cmd_seq.store(in_msg.seq, std::memory_order_release);
                } else if (stop_engine.load(std::memory_order_acquire) && in_ring.empty()) {
                    break;
                } else {
                    cpu_relax();
                }
            }
        });

        pin_thread_to_core(0);
        WireExecMsg rep{};
        for (size_t i = 0; i < ping_ops; ++i) {
            const uint64_t cmd_seq = i + 1;
            WireOrderMsg msg{};
            msg.seq         = cmd_seq;
            msg.enqueue_tsc = rdtsc_begin();
            msg.cmd         = wl.bench_cmds[i];
            while (!in_ring.try_push(msg)) cpu_relax();

            bool got_first = false;
            while (!got_first) {
                if (out_ring.try_pop(rep)) {
                    const uint64_t end_tsc = rdtsc_end();
                    q2e_cy.push_back(rep.engine_tsc);
                    e2e_cy.push_back(end_tsc >= msg.enqueue_tsc ? (end_tsc - msg.enqueue_tsc) : 0);
                    got_first = true;
                } else if (completed_cmd_seq.load(std::memory_order_acquire) >= cmd_seq &&
                           out_ring.empty()) {
                    break;
                } else {
                    cpu_relax();
                }
            }
            while (completed_cmd_seq.load(std::memory_order_acquire) < cmd_seq ||
                   !out_ring.empty()) {
                if (out_ring.try_pop(rep)) do_not_optimize(rep.seq);
                else cpu_relax();
            }
        }
        stop_engine.store(true, std::memory_order_release);
        engine.join();

        auto st_q2e = compute_latency_stats(q2e_cy, cpu.ns_per_cycle);
        auto st_e2e = compute_latency_stats(e2e_cy, cpu.ns_per_cycle);
        std::cout << std::fixed
                  << "  Uncongested (1-in-flight RTT, n=" << ping_ops << "):\n"
                  << "    Queue -> Engine (one-way)  P50=" << std::setprecision(1) << st_q2e.p50_ns
                  << " ns | P99=" << st_q2e.p99_ns << " ns | P99.9=" << st_q2e.p999_ns << " ns\n"
                  << "    Full Wire RTT (Q->E->Q)    P50=" << st_e2e.p50_ns
                  << " ns | P99=" << st_e2e.p99_ns << " ns | P99.9=" << st_e2e.p999_ns << " ns\n";
    }

    // Mode B: Sustained single-item 3-thread throughput.
    {
        static SpscSeqRingBuffer<WireOrderMsg, 8192>  in_ring;
        static SpscSeqRingBuffer<WireExecMsg, 16384>  out_ring;

        std::atomic<bool> prod_done{false};
        std::atomic<bool> eng_done{false};
        FlatTickOrderBook<65536, SwissOrderMap> book(wl.base_price, wl.max_live);
        book.prefault();
        for (const auto& c : wl.warmup_cmds) book.process(c, NullSink{});

        uint64_t reports_received = 0;
        std::thread consumer([&]() {
            pin_thread_to_core(2);
            WireExecMsg msg{};
            while (true) {
                if (out_ring.try_pop(msg)) ++reports_received;
                else if (eng_done.load(std::memory_order_acquire) && out_ring.empty()) break;
                else cpu_relax();
            }
        });

        std::thread engine([&]() {
            pin_thread_to_core(1);
            WireOrderMsg in_msg{};
            uint64_t out_seq = 1;
            auto sink = [&](const ExecReport& r) {
                WireExecMsg out{};
                out.seq = out_seq++;
                out.report = r;
                while (!out_ring.try_push(out)) cpu_relax();
            };
            while (true) {
                if (in_ring.try_pop(in_msg)) book.process(in_msg.cmd, sink);
                else if (prod_done.load(std::memory_order_acquire) && in_ring.empty()) break;
                else cpu_relax();
            }
            eng_done.store(true, std::memory_order_release);
        });

        const auto t0 = std::chrono::steady_clock::now();
        std::thread producer([&]() {
            pin_thread_to_core(0);
            uint64_t seq = 1;
            for (const auto& c : wl.bench_cmds) {
                WireOrderMsg msg{};
                msg.cmd = c;
                msg.seq = seq++;
                while (!in_ring.try_push(msg)) cpu_relax();
            }
            prod_done.store(true, std::memory_order_release);
        });

        producer.join(); engine.join(); consumer.join();
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double mops = (static_cast<double>(wl.bench_cmds.size()) / elapsed_s) / 1e6;
        std::cout << std::fixed
                  << "  Sustained single-item 3-thread (" << wl.bench_cmds.size()
                  << " cmds -> " << reports_received << " reports):\n"
                  << "    End-to-end throughput      " << std::setprecision(2) << mops
                  << " M orders/sec (" << std::setprecision(1)
                  << (elapsed_s * 1e9 / static_cast<double>(wl.bench_cmds.size())) << " ns/order)\n";
    }

    // Mode C: Sustained batched (batch=32) 3-thread throughput.
    {
        static SpscSeqRingBuffer<WireOrderMsg, 8192>  in_ring;
        static SpscSeqRingBuffer<WireExecMsg, 16384>  out_ring;

        constexpr size_t kBatch = 32;
        std::atomic<bool> prod_done{false};
        std::atomic<bool> eng_done{false};
        FlatTickOrderBook<65536, SwissOrderMap> book(wl.base_price, wl.max_live);
        book.prefault();
        for (const auto& c : wl.warmup_cmds) book.process(c, NullSink{});

        uint64_t reports_received = 0;
        std::thread consumer([&]() {
            pin_thread_to_core(2);
            WireExecMsg batch[kBatch]{};
            while (true) {
                const size_t n = out_ring.pop_batch(batch, kBatch);
                if (n > 0) reports_received += n;
                else if (eng_done.load(std::memory_order_acquire) && out_ring.empty()) break;
                else cpu_relax();
            }
        });

        std::thread engine([&]() {
            pin_thread_to_core(1);
            WireOrderMsg in_batch[kBatch]{};
            WireExecMsg  out_buf[kBatch]{};
            size_t out_n = 0;
            uint64_t out_seq = 1;

            auto flush_out = [&]() {
                size_t sent = 0;
                while (sent < out_n) {
                    const size_t k = out_ring.push_batch(out_buf + sent, out_n - sent);
                    if (k == 0) cpu_relax();
                    sent += k;
                }
                out_n = 0;
            };

            auto sink = [&](const ExecReport& r) {
                out_buf[out_n].seq    = out_seq++;
                out_buf[out_n].report = r;
                if (++out_n == kBatch) flush_out();
            };

            while (true) {
                const size_t n = in_ring.pop_batch(in_batch, kBatch);
                if (n > 0) {
                    for (size_t i = 0; i < n; ++i) {
                        book.process(in_batch[i].cmd, sink);
                    }
                    if (out_n > 0) flush_out();
                } else if (prod_done.load(std::memory_order_acquire) && in_ring.empty()) {
                    break;
                } else {
                    cpu_relax();
                }
            }
            if (out_n > 0) flush_out();
            eng_done.store(true, std::memory_order_release);
        });

        const auto t0 = std::chrono::steady_clock::now();
        std::thread producer([&]() {
            pin_thread_to_core(0);
            WireOrderMsg batch[kBatch]{};
            uint64_t seq = 1;
            size_t idx = 0;
            while (idx < wl.bench_cmds.size()) {
                const size_t take = std::min<size_t>(kBatch, wl.bench_cmds.size() - idx);
                for (size_t i = 0; i < take; ++i) {
                    batch[i].cmd = wl.bench_cmds[idx + i];
                    batch[i].seq = seq++;
                }
                size_t pushed = 0;
                while (pushed < take) {
                    const size_t k = in_ring.push_batch(batch + pushed, take - pushed);
                    if (k == 0) cpu_relax();
                    pushed += k;
                }
                idx += take;
            }
            prod_done.store(true, std::memory_order_release);
        });

        producer.join(); engine.join(); consumer.join();
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double mops = (static_cast<double>(wl.bench_cmds.size()) / elapsed_s) / 1e6;
        std::cout << std::fixed
                  << "  Sustained batched (batch=" << kBatch << ") 3-thread ("
                  << wl.bench_cmds.size() << " cmds -> " << reports_received << " reports):\n"
                  << "    End-to-end throughput      " << std::setprecision(2) << mops
                  << " M orders/sec (" << std::setprecision(1)
                  << (elapsed_s * 1e9 / static_cast<double>(wl.bench_cmds.size())) << " ns/order)\n";
    }
}

void write_csv_report(const std::string& path, const std::vector<EngineBenchResult>& results) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "Warning: failed to write CSV to " << path << "\n";
        return;
    }
    out << "engine,op,throughput_mops,avg_ns,p50_ns,p90_ns,p99_ns,p999_ns,max_ns,p50_cy,p99_cy,p999_cy\n";
    for (const auto& r : results) {
        out << '"' << r.name << "\",MIXED,"
            << r.throughput_mops << ',' << r.avg_ns_per_op << ','
            << r.mixed.p50_ns << ',' << r.mixed.p90_ns << ','
            << r.mixed.p99_ns << ',' << r.mixed.p999_ns << ',' << r.mixed.max_ns << ','
            << r.mixed.p50_cy << ',' << r.mixed.p99_cy << ',' << r.mixed.p999_cy << '\n';
        for (size_t k = 0; k < static_cast<size_t>(OpTag::Count); ++k) {
            const auto& s = r.per_op[k];
            out << '"' << r.name << "\",\"" << op_tag_name(static_cast<OpTag>(k)) << "\","
                << ",," << s.p50_ns << ',' << s.p90_ns << ','
                << s.p99_ns << ',' << s.p999_ns << ',' << s.max_ns << ','
                << s.p50_cy << ',' << s.p99_cy << ',' << s.p999_cy << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    size_t resting_orders = 20'000;
    size_t bench_ops      = 500'000;
    Price  level_spread   = 200;
    bool   run_sweep      = true;
    bool   run_pipeline   = true;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--ops" && i + 1 < argc) bench_ops = std::stoull(argv[++i]);
        else if (arg == "--resting" && i + 1 < argc) resting_orders = std::stoull(argv[++i]);
        else if (arg == "--spread" && i + 1 < argc) level_spread = std::stoll(argv[++i]);
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--no-sweep") run_sweep = false;
        else if (arg == "--no-pipeline") run_pipeline = false;
    }

    pin_thread_to_core(0);
    const CpuInfo cpu = calibrate_cpu(200);

    const TaggedWorkload wl = build_tagged_workload(resting_orders, bench_ops, level_spread);

    StlOrderBook stl(wl.max_live);
    PoolCompactOrderBook<OpenAddressingOrderMap>     compact(wl.max_live, 65'536);
    FlatTickOrderBook<65536, OpenAddressingOrderMap> flat_hash(wl.base_price, wl.max_live);
    FlatTickOrderBook<65536, SwissOrderMap>          flat_swiss(wl.base_price, wl.max_live);
    FlatTickOrderBook<65536, DirectOrderIndex>       flat_direct(wl.base_price, wl.max_id);

    std::cout << "========================================================================\n";
    std::cout << "  High-Throughput Limit Order Book & Matching Engine Benchmark\n";
    std::cout << "========================================================================\n";
    std::cout << "  CPU          : " << cpu.brand << "\n";
    std::cout << "  Invariant TSC: " << (cpu.has_invariant_tsc ? "YES" : "NO") << "\n";
    std::cout << std::fixed
              << "  TSC Rate     : " << std::setprecision(3) << cpu.tsc_ghz << " GHz ("
              << cpu.ns_per_cycle << " ns/cycle)\n";
    std::cout << "  Timer Floor  : " << cpu.timer_overhead_cy << " cycles (~"
              << std::setprecision(1) << (cpu.timer_overhead_cy * cpu.ns_per_cycle)
              << " ns, included raw in per-op stats)\n";
    std::cout << "  Workload     : " << resting_orders << " resting orders, "
              << level_spread << " tick half-spread, " << bench_ops << " L3 ops\n";
    std::cout << "  Struct Sizes : OrderCommand=" << sizeof(OrderCommand)
              << "B, ExecReport=" << sizeof(ExecReport)
              << "B, WireOrderMsg=" << sizeof(WireOrderMsg)
              << "B, RingSlot=" << SpscSeqRingBuffer<WireOrderMsg, 1024>::kSlotSize << "B\n";
    std::cout << "  Map Footprints (max_live=" << wl.max_live << ", max_id=" << wl.max_id << "): "
              << "OpenAddr=" << std::setprecision(2) << (flat_hash.order_map_memory_bytes() / (1024.0 * 1024.0)) << "MB, "
              << "Swiss=" << (flat_swiss.order_map_memory_bytes() / (1024.0 * 1024.0)) << "MB, "
              << "Direct=" << (flat_direct.order_map_memory_bytes() / (1024.0 * 1024.0)) << "MB\n";

    std::vector<EngineBenchResult> results;
    results.push_back(run_engine_bench("1. StlOrderBook (map+list)", stl, wl, cpu, false));
    results.push_back(run_engine_bench("2. PoolCompact (vec+hash)", compact, wl, cpu, true));
    results.push_back(run_engine_bench("3. FlatTick (bitset+hash)", flat_hash, wl, cpu, true));
    results.push_back(run_engine_bench("4. FlatTick (bitset+swiss)", flat_swiss, wl, cpu, true));
    results.push_back(run_engine_bench("5. FlatTick (bitset+direct)", flat_direct, wl, cpu, true));

    for (size_t i = 1; i < results.size(); ++i) {
        if (results[i].trades != results[0].trades ||
            results[i].final_orders != results[0].final_orders) {
            std::cerr << "[ERROR] Benchmark divergence detected between "
                      << results[0].name << " and " << results[i].name << "!\n";
            return 1;
        }
    }

    print_throughput_table(results);
    print_per_op_table(results);

    if (run_sweep) run_level_scaling_sweep(cpu);
    if (run_pipeline) run_spsc_pipeline_bench(wl, cpu);
    if (!csv_path.empty()) {
        write_csv_report(csv_path, results);
        std::cout << "\nSaved benchmark CSV to " << csv_path << "\n";
    }
    return 0;
}

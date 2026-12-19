#include "lob/bitset.hpp"
#include "lob/flat_tick_book.hpp"
#include "lob/invariants.hpp"
#include "lob/order_map.hpp"
#include "lob/pool_compact_book.hpp"
#include "lob/replay.hpp"
#include "lob/slab_pool.hpp"
#include "lob/spsc_ring_buffer.hpp"
#include "lob/stl_order_book.hpp"
#include "lob/timing.hpp"
#include "lob/types.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <malloc.h>
#include <new>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Global allocation tracker to PROVE zero hot-path heap allocations.
// ---------------------------------------------------------------------------
namespace {
thread_local bool     g_track_allocs = false;
thread_local uint64_t g_alloc_count  = 0;

struct AllocGuard {
    AllocGuard() { g_alloc_count = 0; g_track_allocs = true; }
    ~AllocGuard() { g_track_allocs = false; }
    uint64_t count() const { return g_alloc_count; }
};
} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define LOB_TEST_NOINLINE __attribute__((noinline))
#else
#define LOB_TEST_NOINLINE
#endif

LOB_TEST_NOINLINE void* operator new(std::size_t size) {
    if (g_track_allocs) ++g_alloc_count;
    if (size == 0) size = 1;
    void* p = std::malloc(size);
    if (!p) throw std::bad_alloc();
    return p;
}

LOB_TEST_NOINLINE void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

LOB_TEST_NOINLINE void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

LOB_TEST_NOINLINE void* operator new(std::size_t size, std::align_val_t align) {
    if (g_track_allocs) ++g_alloc_count;
    if (size == 0) size = 1;
    const std::size_t a = static_cast<std::size_t>(align);
#if defined(_WIN32)
    void* p = _aligned_malloc(size, a < sizeof(void*) ? sizeof(void*) : a);
#else
    void* p = nullptr;
    const std::size_t eff_a = a < sizeof(void*) ? sizeof(void*) : a;
    const std::size_t rounded = (size + eff_a - 1) & ~(eff_a - 1);
    p = std::aligned_alloc(eff_a, rounded);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* ptr, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// ---------------------------------------------------------------------------
// Minimal test harness (explicit failure messages, works even with -DNDEBUG).
// ---------------------------------------------------------------------------
#define REQUIRE(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__              \
                      << "  expression: " << #cond << "\n";                    \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define REQUIRE_MSG(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__              \
                      << "  " << (msg) << "\n";                                \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using namespace lob;

struct VectorSink {
    std::vector<ExecReport> reports;
    void operator()(const ExecReport& r) { reports.push_back(r); }
    void clear() { reports.clear(); }
};

static OrderCommand make_limit(OrderId id, Side side, Price price, Quantity qty,
                               TimeInForce tif = TimeInForce::GTC) {
    return OrderCommand{id, price, qty, CmdType::Add, side, OrderType::Limit, tif, 0};
}
static OrderCommand make_market(OrderId id, Side side, Quantity qty,
                                TimeInForce tif = TimeInForce::IOC) {
    return OrderCommand{id, 0, qty, CmdType::Add, side, OrderType::Market, tif, 0};
}
static OrderCommand make_cancel(OrderId id, Side side = Side::Buy) {
    return OrderCommand{id, 0, 0, CmdType::Cancel, side, OrderType::Limit, TimeInForce::GTC, 0};
}
static OrderCommand make_modify(OrderId id, Price price, Quantity qty, Side side = Side::Buy) {
    return OrderCommand{id, price, qty, CmdType::Modify, side, OrderType::Limit, TimeInForce::GTC, 0};
}

// ---------------------------------------------------------------------------
// 1. Data-structure unit tests
// ---------------------------------------------------------------------------
static void test_slab_pool() {
    SlabPool<OrderCommand> pool(16);
    REQUIRE(pool.capacity() == 16);
    REQUIRE(pool.allocated_count() == 0);
    REQUIRE(pool.free_count() == 16);
    REQUIRE(pool.validate_free_list());

    std::vector<uint32_t> idxs;
    for (int i = 0; i < 16; ++i) {
        const uint32_t idx = pool.allocate();
        REQUIRE(idx != kNullIdx);
        pool[idx].order_id = static_cast<OrderId>(i + 100);
        idxs.push_back(idx);
    }
    REQUIRE(pool.full());
    REQUIRE(pool.allocate() == kNullIdx);
    REQUIRE(pool.validate_free_list());

    // Free odd slots and verify reuse.
    for (size_t i = 1; i < idxs.size(); i += 2) {
        pool.deallocate(idxs[i]);
    }
    REQUIRE(pool.allocated_count() == 8);
    REQUIRE(pool.validate_free_list());

    for (size_t i = 0; i < 8; ++i) {
        const uint32_t idx = pool.allocate();
        REQUIRE(idx != kNullIdx);
    }
    REQUIRE(pool.full());
    REQUIRE(pool.validate_free_list());
    pool.reset();
    REQUIRE(pool.empty());
    REQUIRE(pool.validate_free_list());
    std::cout << "  [PASS] SlabPool\n";
}

static void test_order_maps() {
    // OpenAddressingOrderMap heavy churn (verifies backward-shift deletion!).
    {
        OpenAddressingOrderMap map(4096);
        std::unordered_map<OrderId, uint32_t> oracle;
        std::mt19937_64 rng(12345);
        std::vector<OrderId> keys;

        for (int iter = 0; iter < 150'000; ++iter) {
            const uint64_t r = rng() % 10;
            if ((r < 5 || keys.empty()) && oracle.size() < 4000) {
                const OrderId k = 1 + (rng() % 1'000'000);
                const uint32_t v = static_cast<uint32_t>(iter & 0xFFFF);
                const bool ok_oracle = oracle.emplace(k, v).second;
                const bool ok_map    = map.insert(k, v);
                REQUIRE(ok_map == ok_oracle);
                if (ok_oracle) keys.push_back(k);
            } else if (r < 8 && !keys.empty()) {
                const size_t pos = rng() % keys.size();
                const OrderId k = keys[pos];
                keys[pos] = keys.back();
                keys.pop_back();
                REQUIRE(map.erase(k) == (oracle.erase(k) == 1));
            } else {
                const OrderId k = keys.empty() ? (1 + (rng() % 100)) : keys[rng() % keys.size()];
                const auto it = oracle.find(k);
                const uint32_t got = map.find(k);
                if (it == oracle.end()) REQUIRE(got == kNullIdx);
                else REQUIRE(got == it->second);
            }
            REQUIRE(map.size() == oracle.size());
        }
        for (const auto& [k, v] : oracle) {
            REQUIRE(map.find(k) == v);
        }
        map.clear();
        REQUIRE(map.empty());
    }

    // DirectOrderIndex
    {
        DirectOrderIndex idx(100);
        REQUIRE(idx.find(0) == kNullIdx);
        REQUIRE(idx.find(101) == kNullIdx);
        REQUIRE(!idx.insert(0, 1));
        REQUIRE(!idx.insert(101, 1));
        REQUIRE(idx.insert(1, 42));
        REQUIRE(!idx.insert(1, 99));
        REQUIRE(idx.find(1) == 42);
        REQUIRE(idx.insert(100, 7));
        REQUIRE(idx.find(100) == 7);
        REQUIRE(idx.erase(1));
        REQUIRE(!idx.erase(1));
        REQUIRE(idx.find(1) == kNullIdx);
        REQUIRE(idx.size() == 1);
    }
    std::cout << "  [PASS] OpenAddressingOrderMap + DirectOrderIndex\n";
}

static void test_hierarchical_bitset() {
    HierarchicalBitset<65536> bs;
    std::set<size_t> oracle;
    REQUIRE(bs.empty());
    REQUIRE(bs.find_min() == bs.kNotFound);
    REQUIRE(bs.find_max() == bs.kNotFound);
    REQUIRE(bs.validate_summary());

    // Boundary ticks across 64-bit L2 and 4096-bit L1 word edges.
    const std::vector<size_t> edges = {0, 1, 63, 64, 65, 4095, 4096, 4097, 32767, 32768, 65534, 65535};
    for (size_t e : edges) {
        bs.set(e);
        oracle.insert(e);
        REQUIRE(bs.validate_summary());
    }
    for (size_t e : edges) {
        auto nxt = oracle.upper_bound(e);
        const size_t got_nxt = bs.find_next_above(e);
        REQUIRE(got_nxt == (nxt == oracle.end() ? bs.kNotFound : *nxt));

        auto prv = oracle.lower_bound(e);
        const size_t got_prv = bs.find_prev_below(e);
        REQUIRE(got_prv == (prv == oracle.begin() ? bs.kNotFound : *std::prev(prv)));
    }

    // Randomized stress test vs std::set.
    std::mt19937_64 rng(999);
    for (int i = 0; i < 50'000; ++i) {
        const size_t t = rng() % 65536;
        if ((rng() & 1) == 0) {
            bs.set(t);
            oracle.insert(t);
        } else {
            bs.reset(t);
            oracle.erase(t);
        }
        if ((i & 63) == 0) {
            REQUIRE(bs.validate_summary());
            REQUIRE(bs.find_min() == (oracle.empty() ? bs.kNotFound : *oracle.begin()));
            REQUIRE(bs.find_max() == (oracle.empty() ? bs.kNotFound : *oracle.rbegin()));
            const size_t q = rng() % 65536;
            auto nxt = oracle.upper_bound(q);
            REQUIRE(bs.find_next_above(q) == (nxt == oracle.end() ? bs.kNotFound : *nxt));
            auto prv = oracle.lower_bound(q);
            REQUIRE(bs.find_prev_below(q) == (prv == oracle.begin() ? bs.kNotFound : *std::prev(prv)));
        }
    }
    std::cout << "  [PASS] HierarchicalBitset\n";
}

// ---------------------------------------------------------------------------
// 2. Templated behavioral suite executed identically on ALL 3 engines
// ---------------------------------------------------------------------------
template <typename Book>
static void run_behavioral_suite(Book& book, const char* label) {
    VectorSink sink;
    auto check_inv = [&]() {
        auto inv = book.validate_invariants();
        REQUIRE_MSG(inv.ok, std::string(label) + ": " + inv.message);
    };

    // --- FIFO price-time priority + maker price execution ---
    book.clear();
    sink.clear();
    book.process(make_limit(1, Side::Sell, 10050, 100), sink);
    book.process(make_limit(2, Side::Sell, 10050, 150), sink);
    book.process(make_limit(3, Side::Sell, 10060, 200), sink);
    // Aggressive Buy crosses two levels at limit 10060 -> fills at maker prices 10050, 10050, 10060!
    sink.clear();
    book.process(make_limit(4, Side::Buy, 10060, 300), sink);
    REQUIRE(sink.reports.size() == 3);
    REQUIRE(sink.reports[0] == (ExecReport{4, 1, 10050, 100, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{4, 2, 10050, 150, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[2] == (ExecReport{4, 3, 10060,  50, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.active_orders() == 1);
    REQUIRE(book.ask_total_qty() == 150);
    REQUIRE(book.top_of_book().best_ask == 10060);
    check_inv();

    // --- Modify queue priority rules ---
    book.clear();
    book.process(make_limit(10, Side::Buy, 10000, 100));
    book.process(make_limit(11, Side::Buy, 10000, 100));
    book.process(make_limit(12, Side::Buy, 10000, 100));
    // Reduce qty of #10 -> MUST keep priority at head!
    sink.clear();
    book.process(make_modify(10, 10000, 40), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Modified);
    // Equal qty of #11 -> MUST keep priority ahead of #12!
    book.process(make_modify(11, 10000, 100));
    // Increase qty of #10 -> MUST lose priority and move to tail behind #12!
    book.process(make_modify(10, 10000, 80));
    check_inv();
    // Verify exact FIFO queue order: [#11(100), #12(100), #10(80)]
    {
        auto snap = book.snapshot();
        REQUIRE(snap.bids.size() == 1);
        REQUIRE(snap.bids[0].orders.size() == 3);
        REQUIRE(snap.bids[0].orders[0].id == 11 && snap.bids[0].orders[0].qty == 100);
        REQUIRE(snap.bids[0].orders[1].id == 12 && snap.bids[0].orders[1].qty == 100);
        REQUIRE(snap.bids[0].orders[2].id == 10 && snap.bids[0].orders[2].qty == 80);
    }
    // Increase qty of tail (#10) stays at tail.
    book.process(make_modify(10, 10000, 120));
    {
        auto snap = book.snapshot();
        REQUIRE(snap.bids[0].orders[2].id == 10 && snap.bids[0].orders[2].qty == 120);
        REQUIRE(snap.bid_total_qty == 320);
    }
    // Modify qty to 0 acts as Cancel.
    sink.clear();
    book.process(make_modify(12, 10000, 0), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Cancelled);
    REQUIRE(sink.reports[0].qty == 100);
    REQUIRE(book.active_orders() == 2);
    check_inv();

    // --- Modify reprice crossing the opposite side (partial fill + rest remainder) ---
    book.process(make_limit(20, Side::Sell, 10010, 50));
    book.process(make_limit(21, Side::Sell, 10020, 60));
    sink.clear();
    book.process(make_modify(11, 10015, 90), sink);  // crosses #20 (50), rests 40 @ 10015
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{11, 20, 10010, 50, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{11,  0, 10015, 40, ExecType::Modified, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.top_of_book().best_bid == 10015);
    REQUIRE(book.top_of_book().best_ask == 10020);
    check_inv();

    // --- Modify reprice crossing & fully filling (must remove order + free slot!) ---
    sink.clear();
    book.process(make_modify(11, 10025, 60), sink);  // fills #21 completely
    REQUIRE(sink.reports.size() == 1);
    REQUIRE(sink.reports[0] == (ExecReport{11, 21, 10020, 60, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.active_orders() == 1);
    REQUIRE(!book.top_of_book().has_ask);
    check_inv();

    // --- Cancel head/middle/tail/sole/unknown ---
    book.clear();
    book.process(make_limit(1, Side::Buy, 10000, 10));
    book.process(make_limit(2, Side::Buy, 10000, 20));
    book.process(make_limit(3, Side::Buy, 10000, 30));
    sink.clear();
    book.process(make_cancel(2), sink);  // middle
    book.process(make_cancel(1), sink);  // head
    book.process(make_cancel(3), sink);  // tail & sole
    book.process(make_cancel(3), sink);  // double cancel -> reject
    REQUIRE(sink.reports[0].exec_type == ExecType::Cancelled && sink.reports[0].qty == 20);
    REQUIRE(sink.reports[1].exec_type == ExecType::Cancelled && sink.reports[1].qty == 10);
    REQUIRE(sink.reports[2].exec_type == ExecType::Cancelled && sink.reports[2].qty == 30);
    REQUIRE(sink.reports[3].exec_type == ExecType::Rejected &&
            sink.reports[3].reject_reason == RejectReason::OrderNotFound);
    REQUIRE(book.active_orders() == 0);
    REQUIRE(!book.top_of_book().has_bid);
    check_inv();

    // --- Sparse tick gap jump (tests HierarchicalBitset multi-word skips) ---
    book.clear();
    book.process(make_limit(1, Side::Buy, 10005, 50));
    book.process(make_limit(2, Side::Buy, 30000, 50));
    book.process(make_limit(3, Side::Sell, 31000, 50));
    book.process(make_limit(4, Side::Sell, 55000, 50));
    book.process(make_cancel(2));
    book.process(make_cancel(3));
    REQUIRE(book.top_of_book().best_bid == 10005);
    REQUIRE(book.top_of_book().best_ask == 55000);
    check_inv();

    // --- Market order (partial fill + Expired remainder) ---
    sink.clear();
    book.process(make_market(5, Side::Buy, 80), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{5, 4, 55000, 50, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{5, 0,     0, 30, ExecType::Expired, Side::Buy, RejectReason::None, 0}));
    REQUIRE(!book.top_of_book().has_ask);
    check_inv();

    // --- IOC Limit order ---
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 40));
    book.process(make_limit(2, Side::Sell, 10020, 40));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10010, 70, TimeInForce::IOC), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{3, 1, 10010, 40, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{3, 0, 10010, 30, ExecType::Expired, Side::Buy, RejectReason::None, 0}));
    REQUIRE(!book.top_of_book().has_bid);  // IOC never rests!
    check_inv();

    // --- FOK Limit order: fail by 1 share (ZERO mutation!), then succeed ---
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 40));
    book.process(make_limit(2, Side::Sell, 10015, 59));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10015, 100, TimeInForce::FOK), sink);
    REQUIRE(sink.reports.size() == 1);
    REQUIRE(sink.reports[0].exec_type == ExecType::Expired && sink.reports[0].qty == 100);
    REQUIRE(book.ask_total_qty() == 99);
    REQUIRE(book.active_orders() == 2);
    check_inv();
    // Add the missing 1 share and retry FOK.
    book.process(make_limit(4, Side::Sell, 10015, 1));
    sink.clear();
    book.process(make_limit(5, Side::Buy, 10015, 100, TimeInForce::FOK), sink);
    REQUIRE(sink.reports.size() == 3);
    REQUIRE(sink.reports[0].qty == 40 && sink.reports[1].qty == 59 && sink.reports[2].qty == 1);
    REQUIRE(book.active_orders() == 0);
    check_inv();

    // --- Validation rejections ---
    sink.clear();
    book.process(make_limit(0, Side::Buy, 10000, 10), sink);
    book.process(make_limit(99, Side::Buy, 10000, 0), sink);
    book.process(make_limit(99, Side::Buy, 10000, 10), sink);
    book.process(make_limit(99, Side::Sell, 10050, 10), sink);  // duplicate ID
    book.process(make_modify(7777, 10000, 10), sink);           // unknown modify
    REQUIRE(sink.reports[0].reject_reason == RejectReason::InvalidCommand);
    REQUIRE(sink.reports[1].reject_reason == RejectReason::InvalidQty);
    REQUIRE(sink.reports[2].exec_type == ExecType::Accepted);
    REQUIRE(sink.reports[3].reject_reason == RejectReason::DuplicateId);
    REQUIRE(sink.reports[4].reject_reason == RejectReason::OrderNotFound);
    check_inv();

    // --- Crossing GTC Limit partially fills and rests remainder ---
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 30));
    sink.clear();
    book.process(make_limit(2, Side::Buy, 10010, 100), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{2, 1, 10010, 30, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{2, 0, 10010, 70, ExecType::Accepted, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.top_of_book().best_bid == 10010 && book.top_of_book().bid_qty == 70);
    check_inv();

    std::cout << "  [PASS] Behavioral suite: " << label << "\n";
}

// ---------------------------------------------------------------------------
// 3. Zero-allocation verification on hot path
// ---------------------------------------------------------------------------
static void test_zero_hot_path_allocations() {
    GeneratorConfig cfg;
    cfg.num_commands   = 100'000;
    cfg.warmup_resting = 2'000;
    const auto cmds = generate_l3_flow(cfg);

    CountingSink sink;

    // Sanity check: StlOrderBook DOES allocate on the heap.
    {
        StlOrderBook stl;
        AllocGuard guard;
        for (const auto& c : cmds) stl.process(c, sink);
        REQUIRE(guard.count() > 0);
        std::cout << "  [INFO] StlOrderBook heap allocations during 102k ops: "
                  << guard.count() << "\n";
    }

    // PoolCompactOrderBook MUST perform exactly 0 heap allocations.
    {
        PoolCompactOrderBook<> pool_book(200'000, 16'384);
        pool_book.prefault();
        sink.reset();
        uint64_t allocs = 0;
        {
            AllocGuard guard;
            for (const auto& c : cmds) pool_book.process(c, sink);
            allocs = guard.count();
        }
        REQUIRE_MSG(allocs == 0,
                    "PoolCompactOrderBook performed " + std::to_string(allocs) + " heap allocations!");
        REQUIRE(pool_book.validate_invariants().ok);
        std::cout << "  [PASS] PoolCompactOrderBook hot-path allocations = 0\n";
    }

    // FlatTickOrderBook MUST perform exactly 0 heap allocations.
    {
        FlatTickOrderBook<65536> flat_book(cfg.base_price, 200'000);
        flat_book.prefault();
        sink.reset();
        uint64_t allocs = 0;
        {
            AllocGuard guard;
            for (const auto& c : cmds) flat_book.process(c, sink);
            allocs = guard.count();
        }
        REQUIRE_MSG(allocs == 0,
                    "FlatTickOrderBook performed " + std::to_string(allocs) + " heap allocations!");
        REQUIRE(flat_book.validate_invariants().ok);
        std::cout << "  [PASS] FlatTickOrderBook hot-path allocations = 0\n";
    }
}

// ---------------------------------------------------------------------------
// 4. FlatTick bounds & Pool exhaustion safety checks
// ---------------------------------------------------------------------------
static void test_capacity_and_bounds() {
    VectorSink sink;
    // Price out of range on FlatTickOrderBook (does NOT corrupt memory or mutate!).
    {
        FlatTickOrderBook<1024> book(10'000, 128);
        book.process(make_limit(1, Side::Buy, 9999, 10), sink);
        book.process(make_limit(2, Side::Sell, 11024, 10), sink);
        book.process(make_limit(3, Side::Buy, 10000, 10), sink);
        book.process(make_modify(3, 12000, 10), sink);  // out-of-range modify keeps #3 resting!
        REQUIRE(sink.reports[0].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[1].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[2].exec_type == ExecType::Accepted);
        REQUIRE(sink.reports[3].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(book.active_orders() == 1);
        REQUIRE(book.validate_invariants().ok);
    }

    // PoolFull reject is atomic (no partial fill followed by failed rest).
    {
        FlatTickOrderBook<1024> book(10'000, 2);
        sink.clear();
        book.process(make_limit(1, Side::Sell, 10100, 10), sink);
        book.process(make_limit(2, Side::Buy,  10050, 10), sink);
        book.process(make_limit(3, Side::Buy,  10100, 50), sink);  // would fill #1 and rest 40, but pool full!
        REQUIRE(sink.reports.back().exec_type == ExecType::Rejected);
        REQUIRE(sink.reports.back().reject_reason == RejectReason::PoolFull);
        REQUIRE(book.top_of_book().best_ask == 10100 && book.top_of_book().ask_qty == 10);
        REQUIRE(book.validate_invariants().ok);
    }

    // DirectOrderIndex out-of-range ID handled gracefully without crashing/asserting.
    {
        FlatTickOrderBook<1024, DirectOrderIndex> book(10'000, 100);
        sink.clear();
        book.process(make_limit(500, Side::Buy, 10050, 10), sink);
        REQUIRE(sink.reports[0].exec_type == ExecType::Rejected);
        REQUIRE(sink.reports[0].reject_reason == RejectReason::MapFull);
        REQUIRE(book.validate_invariants().ok);
    }

    // PoolCompactOrderBook LevelsFull handled cleanly.
    {
        PoolCompactOrderBook<> book(100, 2);
        sink.clear();
        book.process(make_limit(1, Side::Buy, 100, 10), sink);
        book.process(make_limit(2, Side::Buy, 101, 10), sink);
        book.process(make_limit(3, Side::Buy, 102, 10), sink);  // 3rd bid level rejected!
        REQUIRE(sink.reports.back().reject_reason == RejectReason::LevelsFull);
        REQUIRE(book.bid_level_count() == 2);
        REQUIRE(book.validate_invariants().ok);
    }

    std::cout << "  [PASS] Capacity, bounds, and atomic rejection checks\n";
}

// ---------------------------------------------------------------------------
// 5. Differential fuzz + invariant checker (all 3 engines + DirectOrderIndex)
// ---------------------------------------------------------------------------
static void test_differential_fuzz() {
    GeneratorConfig cfg;
    cfg.num_commands        = 200'000;
    cfg.warmup_resting      = 5'000;
    cfg.emit_random_invalid = true;
    const auto cmds = generate_l3_flow(cfg);

    StlOrderBook                              stl(250'000);
    PoolCompactOrderBook<>                    pool_b(250'000, 65'536);
    FlatTickOrderBook<65536>                  flat_b(cfg.base_price, 250'000);
    FlatTickOrderBook<65536, DirectOrderIndex> flat_d(cfg.base_price, 1'000'000);

    VectorSink r_stl, r_pool, r_flat, r_flatd;
    size_t total_reports = 0;

    for (size_t i = 0; i < cmds.size(); ++i) {
        r_stl.clear();
        r_pool.clear();
        r_flat.clear();
        r_flatd.clear();

        stl.process(cmds[i], r_stl);
        pool_b.process(cmds[i], r_pool);
        flat_b.process(cmds[i], r_flat);
        // Note: skip out-of-range synthetic invalid IDs for DirectOrderIndex only.
        const bool direct_valid_id = (cmds[i].order_id < 1'000'000);
        if (direct_valid_id) {
            flat_d.process(cmds[i], r_flatd);
        }

        REQUIRE_MSG(r_stl.reports == r_pool.reports,
                    "ExecReport mismatch Stl vs PoolCompact at cmd " + std::to_string(i));
        REQUIRE_MSG(r_stl.reports == r_flat.reports,
                    "ExecReport mismatch Stl vs FlatTick at cmd " + std::to_string(i));
        if (direct_valid_id) {
            REQUIRE_MSG(r_stl.reports == r_flatd.reports,
                        "ExecReport mismatch Stl vs FlatTick<Direct> at cmd " + std::to_string(i));
        }
        total_reports += r_stl.reports.size();

        if ((i + 1) % 25'000 == 0 || i + 1 == cmds.size()) {
            REQUIRE_MSG(stl.validate_invariants().ok, stl.validate_invariants().message);
            REQUIRE_MSG(pool_b.validate_invariants().ok, pool_b.validate_invariants().message);
            REQUIRE_MSG(flat_b.validate_invariants().ok, flat_b.validate_invariants().message);
            REQUIRE_MSG(flat_d.validate_invariants().ok, flat_d.validate_invariants().message);

            const BookSnapshot s_stl  = stl.snapshot();
            const BookSnapshot s_pool = pool_b.snapshot();
            const BookSnapshot s_flat = flat_b.snapshot();
            const BookSnapshot s_fd   = flat_d.snapshot();

            const std::string d1 = diff_snapshots(s_stl, s_pool, "Stl", "PoolCompact");
            REQUIRE_MSG(d1.empty(), "cmd " + std::to_string(i) + ": " + d1);
            const std::string d2 = diff_snapshots(s_stl, s_flat, "Stl", "FlatTick");
            REQUIRE_MSG(d2.empty(), "cmd " + std::to_string(i) + ": " + d2);
            const std::string d3 = diff_snapshots(s_stl, s_fd, "Stl", "FlatTick<Direct>");
            REQUIRE_MSG(d3.empty(), "cmd " + std::to_string(i) + ": " + d3);
        }
    }

    std::cout << "  [PASS] Differential fuzz (" << cmds.size() << " cmds, "
              << total_reports << " ExecReports identical across all 4 engines)\n";
}

// ---------------------------------------------------------------------------
// 6. CSV replay round-trip test
// ---------------------------------------------------------------------------
static void test_csv_replay() {
    GeneratorConfig cfg;
    cfg.num_commands   = 10'000;
    cfg.warmup_resting = 500;
    cfg.seed           = 777;
    const auto cmds = generate_l3_flow(cfg);

    const std::string tmp_path = (std::filesystem::temp_directory_path() / "lob_test_trace.csv").string();
    write_l3_csv(tmp_path, cmds);
    const auto loaded = read_l3_csv(tmp_path);
    std::filesystem::remove(tmp_path);

    REQUIRE(loaded.size() == cmds.size());

    StlOrderBook stl;
    PoolCompactOrderBook<> pool_b(50'000, 16'384);
    FlatTickOrderBook<65536> flat_b(cfg.base_price, 50'000);
    CountingSink c1, c2, c3;
    for (const auto& c : loaded) {
        stl.process(c, c1);
        pool_b.process(c, c2);
        flat_b.process(c, c3);
    }
    REQUIRE(c1.trades == c2.trades && c2.trades == c3.trades);
    REQUIRE(c1.traded_qty == c2.traded_qty && c2.traded_qty == c3.traded_qty);
    REQUIRE(diff_snapshots(stl.snapshot(), pool_b.snapshot(), "Stl", "Pool").empty());
    REQUIRE(diff_snapshots(stl.snapshot(), flat_b.snapshot(), "Stl", "Flat").empty());
    std::cout << "  [PASS] CSV replay round-trip (" << loaded.size() << " events)\n";
}

// ---------------------------------------------------------------------------
// 7. SpscSeqRingBuffer end-to-end 3-thread pipeline test
// ---------------------------------------------------------------------------
static void test_spsc_pipeline() {
    // Single-threaded wrap-around unit check.
    {
        SpscSeqRingBuffer<uint64_t, 8> q;
        uint64_t out = 0, seq = 0;
        REQUIRE(q.empty());
        REQUIRE(!q.try_pop(out));
        for (uint64_t i = 0; i < 8; ++i) REQUIRE(q.try_push(i + 100, &seq) && seq == i + 1);
        REQUIRE(!q.try_push(999));
        for (uint64_t i = 0; i < 8; ++i) {
            REQUIRE(q.try_pop(out, &seq));
            REQUIRE(out == i + 100 && seq == i + 1);
        }
        REQUIRE(q.empty());
    }

    GeneratorConfig cfg;
    cfg.num_commands   = 150'000;
    cfg.warmup_resting = 2'000;
    cfg.seed           = 2026;
    const auto cmds = generate_l3_flow(cfg);

    // Reference single-threaded run.
    FlatTickOrderBook<65536> ref_book(cfg.base_price, 200'000);
    CountingSink ref_sink;
    for (const auto& c : cmds) ref_book.process(c, ref_sink);

    // 3-thread pipeline: Producer -> in_ring -> Matching Engine -> out_ring -> Consumer.
    static SpscSeqRingBuffer<WireOrderMsg, 4096> in_ring;
    static SpscSeqRingBuffer<WireExecMsg, 8192>  out_ring;

    std::atomic<bool> producer_done{false};
    std::atomic<bool> engine_done{false};
    FlatTickOrderBook<65536> pipe_book(cfg.base_price, 200'000);
    CountingSink pipe_sink;
    uint64_t in_seq_errors  = 0;
    uint64_t out_seq_errors = 0;

    std::thread consumer([&]() {
        WireExecMsg msg{};
        uint64_t expected_seq = 1;
        uint64_t seq = 0;
        while (true) {
            if (out_ring.try_pop(msg, &seq)) {
                if (seq != expected_seq || msg.seq != expected_seq) ++out_seq_errors;
                ++expected_seq;
                pipe_sink(msg.report);
            } else if (engine_done.load(std::memory_order_acquire) && out_ring.empty()) {
                break;
            } else {
                cpu_relax();
            }
        }
    });

    std::thread engine([&]() {
        WireOrderMsg in_msg{};
        uint64_t expected_in = 1;
        uint64_t next_out_seq = 1;
        uint64_t seq = 0;

        auto ring_sink = [&](const ExecReport& r) {
            WireExecMsg out_msg{};
            out_msg.seq         = next_out_seq++;
            out_msg.enqueue_tsc = in_msg.enqueue_tsc;
            out_msg.engine_tsc  = rdtsc_now();
            out_msg.report      = r;
            while (!out_ring.try_push(out_msg)) {
                cpu_relax();
            }
        };

        while (true) {
            if (in_ring.try_pop(in_msg, &seq)) {
                if (seq != expected_in || in_msg.seq != expected_in) ++in_seq_errors;
                ++expected_in;
                pipe_book.process(in_msg.cmd, ring_sink);
            } else if (producer_done.load(std::memory_order_acquire) && in_ring.empty()) {
                break;
            } else {
                cpu_relax();
            }
        }
        engine_done.store(true, std::memory_order_release);
    });

    std::thread producer([&]() {
        uint64_t next_seq = 1;
        for (const auto& c : cmds) {
            WireOrderMsg msg{};
            msg.seq         = next_seq++;
            msg.enqueue_tsc = rdtsc_now();
            msg.cmd         = c;
            while (!in_ring.try_push(msg)) {
                cpu_relax();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    producer.join();
    engine.join();
    consumer.join();

    REQUIRE(in_seq_errors == 0);
    REQUIRE(out_seq_errors == 0);
    REQUIRE(pipe_sink.total_events == ref_sink.total_events);
    REQUIRE(pipe_sink.trades == ref_sink.trades);
    REQUIRE(pipe_sink.traded_qty == ref_sink.traded_qty);
    REQUIRE(pipe_book.validate_invariants().ok);
    REQUIRE(diff_snapshots(ref_book.snapshot(), pipe_book.snapshot(), "Ref", "Pipe").empty());
    std::cout << "  [PASS] SpscSeqRingBuffer 3-thread pipeline (" << cmds.size()
              << " cmds -> " << pipe_sink.total_events << " reports, 0 seq errors)\n";
}

int main() {
    std::cout << "Running Limit Order Book & Matching Engine test suite...\n";
    test_slab_pool();
    test_order_maps();
    test_hierarchical_bitset();

    {
        StlOrderBook stl;
        run_behavioral_suite(stl, "StlOrderBook");
    }
    {
        PoolCompactOrderBook<> pool_b(10'000, 1024);
        run_behavioral_suite(pool_b, "PoolCompactOrderBook");
    }
    {
        FlatTickOrderBook<65536> flat_b(0, 10'000);
        run_behavioral_suite(flat_b, "FlatTickOrderBook<65536, OpenAddressing>");
    }
    {
        FlatTickOrderBook<65536, DirectOrderIndex> flat_d(0, 10'000);
        run_behavioral_suite(flat_d, "FlatTickOrderBook<65536, DirectOrderIndex>");
    }

    test_capacity_and_bounds();
    test_zero_hot_path_allocations();
    test_differential_fuzz();
    test_csv_replay();
    test_spsc_pipeline();

    std::cout << "ALL TESTS PASSED!\n";
    return 0;
}

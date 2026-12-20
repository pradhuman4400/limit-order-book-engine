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
#include <climits>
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
// Disabled automatically under ASan/TSan so sanitizer interceptors own new/delete.
// ---------------------------------------------------------------------------
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    #define LOB_ALLOC_TRACKER 0
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        #define LOB_ALLOC_TRACKER 0
    #else
        #define LOB_ALLOC_TRACKER 1
    #endif
#else
    #define LOB_ALLOC_TRACKER 1
#endif

namespace {
thread_local bool     g_track_allocs = false;
thread_local uint64_t g_alloc_count  = 0;

struct AllocGuard {
    AllocGuard() { g_alloc_count = 0; g_track_allocs = true; }
    ~AllocGuard() { g_track_allocs = false; }
    uint64_t count() const { return g_alloc_count; }
};
} // namespace

#if LOB_ALLOC_TRACKER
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
    const std::size_t eff_a = a < sizeof(void*) ? sizeof(void*) : a;
    const std::size_t rounded = (size + eff_a - 1) & ~(eff_a - 1);
    void* p = std::aligned_alloc(eff_a, rounded);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

LOB_TEST_NOINLINE void operator delete(void* ptr, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

LOB_TEST_NOINLINE void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
#endif // LOB_ALLOC_TRACKER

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
                               TimeInForce tif = TimeInForce::GTC,
                               uint32_t trader_id = 0,
                               StpPolicy stp = StpPolicy::None) {
    return make_order_cmd(id, price, qty, CmdType::Add, side,
                          OrderType::Limit, tif, 0, trader_id, stp);
}
static OrderCommand make_market(OrderId id, Side side, Quantity qty,
                                TimeInForce tif = TimeInForce::IOC,
                                uint32_t trader_id = 0,
                                StpPolicy stp = StpPolicy::None) {
    return make_order_cmd(id, 0, qty, CmdType::Add, side,
                          OrderType::Market, tif, 0, trader_id, stp);
}
static OrderCommand make_cancel(OrderId id, Side side = Side::Buy) {
    return make_order_cmd(id, 0, 0, CmdType::Cancel, side);
}
static OrderCommand make_modify(OrderId id, Price price, Quantity qty, Side side = Side::Buy) {
    return make_order_cmd(id, price, qty, CmdType::Modify, side);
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

    for (size_t i = 1; i < idxs.size(); i += 2) pool.deallocate(idxs[i]);
    REQUIRE(pool.allocated_count() == 8);
    REQUIRE(pool.validate_free_list());

    for (size_t i = 0; i < 8; ++i) REQUIRE(pool.allocate() != kNullIdx);
    REQUIRE(pool.full());
    REQUIRE(pool.validate_free_list());
    pool.reset();
    REQUIRE(pool.empty());
    REQUIRE(pool.validate_free_list());
    std::cout << "  [PASS] SlabPool\n";
}

template <typename MapT>
static void run_order_map_churn(const char* name, size_t max_elements, size_t iters) {
    MapT map(max_elements);
    std::unordered_map<OrderId, uint32_t> oracle;
    std::mt19937_64 rng(12345);
    std::vector<OrderId> keys;

    for (size_t iter = 0; iter < iters; ++iter) {
        const uint64_t r = rng() % 10;
        if ((r < 5 || keys.empty()) && oracle.size() < max_elements) {
            const OrderId k = 1 + (rng() % (max_elements * 250));
            const uint32_t v = static_cast<uint32_t>(iter & 0xFFFF);
            const bool ok_oracle = oracle.emplace(k, v).second;
            const bool ok_map    = map.insert(k, v);
            REQUIRE_MSG(ok_map == ok_oracle, std::string(name) + " insert mismatch");
            if (ok_oracle) keys.push_back(k);
        } else if (r < 8 && !keys.empty()) {
            const size_t pos = rng() % keys.size();
            const OrderId k = keys[pos];
            keys[pos] = keys.back();
            keys.pop_back();
            REQUIRE_MSG(map.erase(k) == (oracle.erase(k) == 1),
                        std::string(name) + " erase mismatch");
        } else {
            const OrderId k = keys.empty() ? (1 + (rng() % 100)) : keys[rng() % keys.size()];
            const auto it = oracle.find(k);
            const uint32_t got = map.find(k);
            if (it == oracle.end()) REQUIRE_MSG(got == kNullIdx, std::string(name) + " unexpected hit");
            else REQUIRE_MSG(got == it->second, std::string(name) + " value mismatch");
        }
        REQUIRE(map.size() == oracle.size());
    }
    for (const auto& [k, v] : oracle) {
        REQUIRE_MSG(map.find(k) == v, std::string(name) + " final sweep mismatch");
    }
    map.clear();
    REQUIRE(map.empty());
}

static void test_order_maps() {
    run_order_map_churn<OpenAddressingOrderMap>("OpenAddressingOrderMap", 4096, 150'000);
    run_order_map_churn<SwissOrderMap>("SwissOrderMap", 4096, 200'000);

    // High-load small-table churn on SwissOrderMap specifically to stress tombstone
    // creation and zero-allocation in-place `drop_deletes_in_place()`.
    {
        SwissOrderMap swiss(190);  // cap=256, max_size=190 (74% load)
        std::unordered_map<OrderId, uint32_t> oracle;
        std::mt19937_64 rng(0xABCD);
        std::vector<OrderId> keys;
        OrderId next_k = 1;

        for (int i = 0; i < 185; ++i) {
            const OrderId k = next_k++;
            REQUIRE(swiss.insert(k, i));
            oracle[k] = i;
            keys.push_back(k);
        }
        for (int iter = 0; iter < 100'000; ++iter) {
            const size_t pos = rng() % keys.size();
            const OrderId old_k = keys[pos];
            REQUIRE(swiss.erase(old_k));
            oracle.erase(old_k);

            const OrderId new_k = next_k++;
            const uint32_t new_v = static_cast<uint32_t>(iter);
            REQUIRE(swiss.insert(new_k, new_v));
            oracle[new_k] = new_v;
            keys[pos] = new_k;

            if ((iter & 255) == 0) {
                for (const auto& [k, v] : oracle) {
                    REQUIRE_MSG(swiss.find(k) == v, "Swiss compaction lost key!");
                }
            }
        }
        for (const auto& [k, v] : oracle) REQUIRE(swiss.find(k) == v);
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
    std::cout << "  [PASS] OpenAddressingOrderMap + SwissOrderMap (SSE2+compaction) + DirectOrderIndex\n";
}

static void test_hierarchical_bitset() {
    HierarchicalBitset<65536> bs;
    std::set<size_t> oracle;
    REQUIRE(bs.empty());
    REQUIRE(bs.find_min() == bs.kNotFound);
    REQUIRE(bs.find_max() == bs.kNotFound);
    REQUIRE(bs.validate_summary());

    const std::vector<size_t> edges = {0, 1, 63, 64, 65, 4095, 4096, 4097, 32767, 32768, 65534, 65535};
    for (size_t e : edges) {
        bs.set(e);
        oracle.insert(e);
        REQUIRE(bs.validate_summary());
    }
    for (size_t e : edges) {
        auto nxt = oracle.upper_bound(e);
        REQUIRE(bs.find_next_above(e) == (nxt == oracle.end() ? bs.kNotFound : *nxt));
        auto prv = oracle.lower_bound(e);
        REQUIRE(bs.find_prev_below(e) == (prv == oracle.begin() ? bs.kNotFound : *std::prev(prv)));
    }

    std::mt19937_64 rng(999);
    for (int i = 0; i < 50'000; ++i) {
        const size_t t = rng() % 65536;
        if ((rng() & 1) == 0) { bs.set(t); oracle.insert(t); }
        else { bs.reset(t); oracle.erase(t); }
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
// 2. Templated behavioral + STP suite executed identically on ALL engines
// ---------------------------------------------------------------------------
template <typename Book>
static void run_behavioral_suite(Book& book, const char* label) {
    VectorSink sink;
    auto check_inv = [&]() {
        auto inv = book.validate_invariants();
        REQUIRE_MSG(inv.ok, std::string(label) + ": " + inv.message);
    };

    // FIFO price-time priority + maker price execution
    book.clear();
    sink.clear();
    book.process(make_limit(1, Side::Sell, 10050, 100), sink);
    book.process(make_limit(2, Side::Sell, 10050, 150), sink);
    book.process(make_limit(3, Side::Sell, 10060, 200), sink);
    sink.clear();
    book.process(make_limit(4, Side::Buy, 10060, 300), sink);
    REQUIRE(sink.reports.size() == 3);
    REQUIRE(sink.reports[0] == (ExecReport{4, 1, 10050, 100, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{4, 2, 10050, 150, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[2] == (ExecReport{4, 3, 10060,  50, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.active_orders() == 1 && book.ask_total_qty() == 150 && book.top_of_book().best_ask == 10060);
    check_inv();

    // Modify queue priority rules
    book.clear();
    book.process(make_limit(10, Side::Buy, 10000, 100));
    book.process(make_limit(11, Side::Buy, 10000, 100));
    book.process(make_limit(12, Side::Buy, 10000, 100));
    sink.clear();
    book.process(make_modify(10, 10000, 40), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Modified);
    book.process(make_modify(11, 10000, 100));
    book.process(make_modify(10, 10000, 80));
    check_inv();
    {
        auto snap = book.snapshot();
        REQUIRE(snap.bids[0].orders.size() == 3);
        REQUIRE(snap.bids[0].orders[0].id == 11 && snap.bids[0].orders[0].qty == 100);
        REQUIRE(snap.bids[0].orders[1].id == 12 && snap.bids[0].orders[1].qty == 100);
        REQUIRE(snap.bids[0].orders[2].id == 10 && snap.bids[0].orders[2].qty == 80);
    }
    book.process(make_modify(10, 10000, 120));
    REQUIRE(book.snapshot().bids[0].orders[2].id == 10 && book.bid_total_qty() == 320);

    sink.clear();
    book.process(make_modify(12, 10000, 0), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Cancelled && sink.reports[0].qty == 100);
    check_inv();

    // Modify reprice crossing (partial + full)
    book.process(make_limit(20, Side::Sell, 10010, 50));
    book.process(make_limit(21, Side::Sell, 10020, 60));
    sink.clear();
    book.process(make_modify(11, 10015, 90), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{11, 20, 10010, 50, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(sink.reports[1] == (ExecReport{11,  0, 10015, 40, ExecType::Modified, Side::Buy, RejectReason::None, 0}));
    check_inv();

    sink.clear();
    book.process(make_modify(11, 10025, 60), sink);
    REQUIRE(sink.reports.size() == 1);
    REQUIRE(sink.reports[0] == (ExecReport{11, 21, 10020, 60, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.active_orders() == 1 && !book.top_of_book().has_ask);
    check_inv();

    // Cancel head/middle/tail/sole/unknown
    book.clear();
    book.process(make_limit(1, Side::Buy, 10000, 10));
    book.process(make_limit(2, Side::Buy, 10000, 20));
    book.process(make_limit(3, Side::Buy, 10000, 30));
    sink.clear();
    book.process(make_cancel(2), sink);
    book.process(make_cancel(1), sink);
    book.process(make_cancel(3), sink);
    book.process(make_cancel(3), sink);
    REQUIRE(sink.reports[0].exec_type == ExecType::Cancelled && sink.reports[0].qty == 20);
    REQUIRE(sink.reports[1].exec_type == ExecType::Cancelled && sink.reports[1].qty == 10);
    REQUIRE(sink.reports[2].exec_type == ExecType::Cancelled && sink.reports[2].qty == 30);
    REQUIRE(sink.reports[3].reject_reason == RejectReason::OrderNotFound);
    check_inv();

    // Sparse gap + Market + IOC + FOK
    book.clear();
    book.process(make_limit(1, Side::Buy, 10005, 50));
    book.process(make_limit(2, Side::Buy, 30000, 50));
    book.process(make_limit(3, Side::Sell, 31000, 50));
    book.process(make_limit(4, Side::Sell, 55000, 50));
    book.process(make_cancel(2));
    book.process(make_cancel(3));
    REQUIRE(book.top_of_book().best_bid == 10005 && book.top_of_book().best_ask == 55000);
    sink.clear();
    book.process(make_market(5, Side::Buy, 80), sink);
    REQUIRE(sink.reports.size() == 2 && sink.reports[0].qty == 50 && sink.reports[1].exec_type == ExecType::Expired);
    check_inv();

    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 40));
    book.process(make_limit(2, Side::Sell, 10020, 40));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10010, 70, TimeInForce::IOC), sink);
    REQUIRE(sink.reports.size() == 2 && sink.reports[1].exec_type == ExecType::Expired && !book.top_of_book().has_bid);
    check_inv();

    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 40));
    book.process(make_limit(2, Side::Sell, 10015, 59));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10015, 100, TimeInForce::FOK), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Expired && book.ask_total_qty() == 99);
    book.process(make_limit(4, Side::Sell, 10015, 1));
    sink.clear();
    book.process(make_limit(5, Side::Buy, 10015, 100, TimeInForce::FOK), sink);
    REQUIRE(sink.reports.size() == 3 && book.active_orders() == 0);
    check_inv();

    // --- Self-Trade Prevention (STP) ---
    // 1. StpPolicy::None allows self-trade
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None));
    sink.clear();
    book.process(make_limit(2, Side::Buy, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Trade);
    check_inv();

    // 2. CancelResting: cancels own maker, continues matching counterparty
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None));
    book.process(make_limit(2, Side::Sell, 10010, 60, TimeInForce::GTC, 8, StpPolicy::None));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10010, 40, TimeInForce::GTC, 7, StpPolicy::CancelResting), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{1, 3, 10010, 50, ExecType::Cancelled, Side::Sell, RejectReason::None, kExecFlagStp}));
    REQUIRE(sink.reports[1] == (ExecReport{3, 2, 10010, 40, ExecType::Trade, Side::Buy, RejectReason::None, 0}));
    REQUIRE(book.active_orders() == 1 && book.ask_total_qty() == 20);
    check_inv();

    // 3. CancelAggressor: leaves resting maker untouched, expires remaining aggressor (does NOT rest!)
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None));
    sink.clear();
    book.process(make_limit(2, Side::Buy, 10010, 80, TimeInForce::GTC, 7, StpPolicy::CancelAggressor), sink);
    REQUIRE(sink.reports.size() == 1);
    REQUIRE(sink.reports[0] == (ExecReport{2, 0, 10010, 80, ExecType::Expired, Side::Buy, RejectReason::None, kExecFlagStp}));
    REQUIRE(book.active_orders() == 1 && book.ask_total_qty() == 50 && !book.top_of_book().has_bid);
    check_inv();

    // 4. CancelBoth: cancels resting maker AND expires remaining aggressor
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None));
    sink.clear();
    book.process(make_limit(2, Side::Buy, 10010, 80, TimeInForce::GTC, 7, StpPolicy::CancelBoth), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0] == (ExecReport{1, 2, 10010, 50, ExecType::Cancelled, Side::Sell, RejectReason::None, kExecFlagStp}));
    REQUIRE(sink.reports[1] == (ExecReport{2, 0, 10010, 80, ExecType::Expired, Side::Buy, RejectReason::None, kExecFlagStp}));
    REQUIRE(book.active_orders() == 0);
    check_inv();

    // 5. FOK + STP: CancelResting skips own liquidity; CancelAggressor expires immediately
    book.clear();
    book.process(make_limit(1, Side::Sell, 10010, 50, TimeInForce::GTC, 7, StpPolicy::None));
    book.process(make_limit(2, Side::Sell, 10010, 50, TimeInForce::GTC, 8, StpPolicy::None));
    sink.clear();
    book.process(make_limit(3, Side::Buy, 10010, 60, TimeInForce::FOK, 7, StpPolicy::CancelResting), sink);
    REQUIRE(sink.reports.size() == 1 && sink.reports[0].exec_type == ExecType::Expired && book.active_orders() == 2);
    sink.clear();
    book.process(make_limit(4, Side::Buy, 10010, 50, TimeInForce::FOK, 7, StpPolicy::CancelResting), sink);
    REQUIRE(sink.reports.size() == 2 && sink.reports[0].exec_type == ExecType::Cancelled && sink.reports[1].exec_type == ExecType::Trade);
    REQUIRE(book.active_orders() == 0);
    check_inv();

    // 6. Modify reprice triggering CancelBoth (zero pool leak!)
    book.clear();
    book.process(make_limit(1, Side::Sell, 10020, 40, TimeInForce::GTC, 9, StpPolicy::CancelBoth));
    book.process(make_limit(2, Side::Buy,  10010, 30, TimeInForce::GTC, 9, StpPolicy::CancelBoth));
    sink.clear();
    book.process(make_modify(2, 10020, 30, Side::Buy), sink);
    REQUIRE(sink.reports.size() == 2);
    REQUIRE(sink.reports[0].exec_type == ExecType::Cancelled && sink.reports[0].reserved == kExecFlagStp);
    REQUIRE(sink.reports[1].exec_type == ExecType::Expired && sink.reports[1].reserved == kExecFlagStp);
    REQUIRE(book.active_orders() == 0);
    check_inv();

    // Validation rejections
    sink.clear();
    book.process(make_limit(0, Side::Buy, 10000, 10), sink);
    book.process(make_limit(99, Side::Buy, 10000, 0), sink);
    book.process(make_limit(99, Side::Buy, 10000, 10), sink);
    book.process(make_limit(99, Side::Sell, 10050, 10), sink);
    book.process(make_modify(7777, 10000, 10), sink);
    REQUIRE(sink.reports[0].reject_reason == RejectReason::InvalidCommand);
    REQUIRE(sink.reports[1].reject_reason == RejectReason::InvalidQty);
    REQUIRE(sink.reports[2].exec_type == ExecType::Accepted);
    REQUIRE(sink.reports[3].reject_reason == RejectReason::DuplicateId);
    REQUIRE(sink.reports[4].reject_reason == RejectReason::OrderNotFound);
    check_inv();

    std::cout << "  [PASS] Behavioral + STP suite: " << label << "\n";
}

// ---------------------------------------------------------------------------
// 3. Zero-allocation verification on hot path
// ---------------------------------------------------------------------------
static void test_zero_hot_path_allocations() {
#if !LOB_ALLOC_TRACKER
    std::cout << "  [SKIP] Allocation counter disabled under ASan/TSan\n";
    return;
#endif
    GeneratorConfig cfg;
    cfg.num_commands   = 100'000;
    cfg.warmup_resting = 2'000;
    cfg.num_traders    = 8;
    const auto cmds = generate_l3_flow(cfg);
    CountingSink sink;

    {
        StlOrderBook stl;
        AllocGuard guard;
        for (const auto& c : cmds) stl.process(c, sink);
        REQUIRE(guard.count() > 0);
        std::cout << "  [INFO] StlOrderBook heap allocations during 102k ops: "
                  << guard.count() << "\n";
    }
    {
        PoolCompactOrderBook<> b(200'000, 16'384);
        b.prefault();
        sink.reset();
        uint64_t allocs = 0;
        { AllocGuard guard; for (const auto& c : cmds) b.process(c, sink); allocs = guard.count(); }
        REQUIRE_MSG(allocs == 0, "PoolCompactOrderBook allocated " + std::to_string(allocs));
        REQUIRE(b.validate_invariants().ok);
        std::cout << "  [PASS] PoolCompactOrderBook hot-path allocations = 0\n";
    }
    {
        FlatTickOrderBook<65536, OpenAddressingOrderMap> b(cfg.base_price, 200'000);
        b.prefault();
        sink.reset();
        uint64_t allocs = 0;
        { AllocGuard guard; for (const auto& c : cmds) b.process(c, sink); allocs = guard.count(); }
        REQUIRE_MSG(allocs == 0, "FlatTick<OpenAddressing> allocated " + std::to_string(allocs));
        REQUIRE(b.validate_invariants().ok);
        std::cout << "  [PASS] FlatTickOrderBook<OpenAddressing> hot-path allocations = 0\n";
    }
    {
        FlatTickOrderBook<65536, SwissOrderMap> b(cfg.base_price, 200'000);
        b.prefault();
        sink.reset();
        uint64_t allocs = 0;
        { AllocGuard guard; for (const auto& c : cmds) b.process(c, sink); allocs = guard.count(); }
        REQUIRE_MSG(allocs == 0, "FlatTick<SwissOrderMap> allocated " + std::to_string(allocs));
        REQUIRE(b.validate_invariants().ok);
        std::cout << "  [PASS] FlatTickOrderBook<SwissOrderMap> hot-path allocations = 0\n";
    }
}

// ---------------------------------------------------------------------------
// 4. FlatTick bounds (incl. INT64_MIN/INT64_MAX UB check), Pool exhaustion, TrustedUniqueIds
// ---------------------------------------------------------------------------
static void test_capacity_and_bounds() {
    VectorSink sink;
    {
        FlatTickOrderBook<1024> book(10'000, 128);
        book.process(make_limit(1, Side::Buy, 9999, 10), sink);
        book.process(make_limit(2, Side::Sell, 11024, 10), sink);
        book.process(make_limit(3, Side::Buy, INT64_MIN, 10), sink);
        book.process(make_limit(4, Side::Sell, INT64_MAX, 10), sink);
        book.process(make_limit(5, Side::Buy, 10000, 10), sink);
        book.process(make_modify(5, 12000, 10), sink);
        REQUIRE(sink.reports[0].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[1].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[2].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[3].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[4].exec_type == ExecType::Accepted);
        REQUIRE(sink.reports[5].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(book.active_orders() == 1 && book.validate_invariants().ok);
    }
    // Negative base_price with INT64_MAX check
    {
        FlatTickOrderBook<1024> book(-500, 64);
        sink.clear();
        book.process(make_limit(1, Side::Buy, INT64_MAX, 10), sink);
        book.process(make_limit(2, Side::Buy, -500, 10), sink);
        REQUIRE(sink.reports[0].reject_reason == RejectReason::PriceOutOfRange);
        REQUIRE(sink.reports[1].exec_type == ExecType::Accepted);
        REQUIRE(book.validate_invariants().ok);
    }
    // Atomic PoolFull reject
    {
        FlatTickOrderBook<1024> book(10'000, 2);
        sink.clear();
        book.process(make_limit(1, Side::Sell, 10100, 10), sink);
        book.process(make_limit(2, Side::Buy,  10050, 10), sink);
        book.process(make_limit(3, Side::Buy,  10100, 50), sink);
        REQUIRE(sink.reports.back().reject_reason == RejectReason::PoolFull);
        REQUIRE(book.top_of_book().best_ask == 10100 && book.top_of_book().ask_qty == 10);
        REQUIRE(book.validate_invariants().ok);
    }
    // TrustedUniqueIds policy smoke check
    {
        FlatTickOrderBook<1024, DirectOrderIndex, true> book(10'000, 100);
        book.process(make_limit(1, Side::Sell, 10100, 20));
        sink.clear();
        book.process(make_limit(2, Side::Buy,  10100, 30), sink);
        REQUIRE(sink.reports.size() == 2 && sink.reports[0].exec_type == ExecType::Trade &&
                sink.reports[1].exec_type == ExecType::Accepted);
        REQUIRE(book.validate_invariants().ok);
    }
    // DirectOrderIndex out-of-range ID
    {
        FlatTickOrderBook<1024, DirectOrderIndex> book(10'000, 100);
        sink.clear();
        book.process(make_limit(500, Side::Buy, 10050, 10), sink);
        REQUIRE(sink.reports[0].reject_reason == RejectReason::MapFull);
        REQUIRE(book.validate_invariants().ok);
    }
    // PoolCompact LevelsFull
    {
        PoolCompactOrderBook<> book(100, 2);
        sink.clear();
        book.process(make_limit(1, Side::Buy, 100, 10), sink);
        book.process(make_limit(2, Side::Buy, 101, 10), sink);
        book.process(make_limit(3, Side::Buy, 102, 10), sink);
        REQUIRE(sink.reports.back().reject_reason == RejectReason::LevelsFull);
        REQUIRE(book.bid_level_count() == 2 && book.validate_invariants().ok);
    }
    std::cout << "  [PASS] Capacity, UB-free extreme prices, TrustedUniqueIds, atomic rejection checks\n";
}

// ---------------------------------------------------------------------------
// 5. Differential fuzz + STP + invariant checker across ALL 5 engine configs
// ---------------------------------------------------------------------------
static void test_differential_fuzz() {
    GeneratorConfig cfg;
    cfg.num_commands        = 200'000;
    cfg.warmup_resting      = 5'000;
    cfg.emit_random_invalid = true;
    cfg.num_traders         = 8;  // Active STP across all 4 policies!
    const auto cmds = generate_l3_flow(cfg);

    StlOrderBook                                     stl(250'000);
    PoolCompactOrderBook<OpenAddressingOrderMap>     pool_b(250'000, 65'536);
    FlatTickOrderBook<65536, OpenAddressingOrderMap> flat_h(cfg.base_price, 250'000);
    FlatTickOrderBook<65536, SwissOrderMap>          flat_s(cfg.base_price, 250'000);
    FlatTickOrderBook<65536, DirectOrderIndex>       flat_d(cfg.base_price, 1'000'000);

    VectorSink r_stl, r_pool, r_flath, r_flats, r_flatd;
    size_t total_reports = 0;
    size_t stp_events    = 0;

    for (size_t i = 0; i < cmds.size(); ++i) {
        r_stl.clear(); r_pool.clear(); r_flath.clear(); r_flats.clear(); r_flatd.clear();

        stl.process(cmds[i], r_stl);
        pool_b.process(cmds[i], r_pool);
        flat_h.process(cmds[i], r_flath);
        flat_s.process(cmds[i], r_flats);
        const bool direct_valid_id = (cmds[i].order_id < 1'000'000);
        if (direct_valid_id) flat_d.process(cmds[i], r_flatd);

        REQUIRE_MSG(r_stl.reports == r_pool.reports, "Mismatch Stl vs PoolCompact @ " + std::to_string(i));
        REQUIRE_MSG(r_stl.reports == r_flath.reports, "Mismatch Stl vs FlatTick<Hash> @ " + std::to_string(i));
        REQUIRE_MSG(r_stl.reports == r_flats.reports, "Mismatch Stl vs FlatTick<Swiss> @ " + std::to_string(i));
        if (direct_valid_id) {
            REQUIRE_MSG(r_stl.reports == r_flatd.reports, "Mismatch Stl vs FlatTick<Direct> @ " + std::to_string(i));
        }

        for (const auto& r : r_stl.reports) {
            if ((r.reserved & kExecFlagStp) != 0) ++stp_events;
        }
        total_reports += r_stl.reports.size();

        if ((i + 1) % 25'000 == 0 || i + 1 == cmds.size()) {
            REQUIRE_MSG(stl.validate_invariants().ok, stl.validate_invariants().message);
            REQUIRE_MSG(pool_b.validate_invariants().ok, pool_b.validate_invariants().message);
            REQUIRE_MSG(flat_h.validate_invariants().ok, flat_h.validate_invariants().message);
            REQUIRE_MSG(flat_s.validate_invariants().ok, flat_s.validate_invariants().message);
            REQUIRE_MSG(flat_d.validate_invariants().ok, flat_d.validate_invariants().message);

            const BookSnapshot s_stl   = stl.snapshot();
            REQUIRE_MSG(diff_snapshots(s_stl, pool_b.snapshot(), "Stl", "Pool").empty(), "snap diff Pool");
            REQUIRE_MSG(diff_snapshots(s_stl, flat_h.snapshot(), "Stl", "FlatH").empty(), "snap diff FlatH");
            REQUIRE_MSG(diff_snapshots(s_stl, flat_s.snapshot(), "Stl", "FlatS").empty(), "snap diff FlatS");
            REQUIRE_MSG(diff_snapshots(s_stl, flat_d.snapshot(), "Stl", "FlatD").empty(), "snap diff FlatD");
        }
    }

    REQUIRE(stp_events > 0);
    std::cout << "  [PASS] Differential fuzz (" << cmds.size() << " cmds, "
              << total_reports << " ExecReports, " << stp_events
              << " STP events identical across all 5 engines)\n";
}

// ---------------------------------------------------------------------------
// 6. CSV replay round-trip test (including trader_id + STP columns)
// ---------------------------------------------------------------------------
static void test_csv_replay() {
    GeneratorConfig cfg;
    cfg.num_commands   = 10'000;
    cfg.warmup_resting = 500;
    cfg.seed           = 777;
    cfg.num_traders    = 4;
    const auto cmds = generate_l3_flow(cfg);

    const std::string tmp_path = (std::filesystem::temp_directory_path() / "lob_test_trace.csv").string();
    write_l3_csv(tmp_path, cmds);
    const auto loaded = read_l3_csv(tmp_path);
    std::filesystem::remove(tmp_path);

    REQUIRE(loaded.size() == cmds.size());
    StlOrderBook stl;
    PoolCompactOrderBook<> pool_b(50'000, 16'384);
    FlatTickOrderBook<65536, SwissOrderMap> flat_s(cfg.base_price, 50'000);
    CountingSink c1, c2, c3;
    for (const auto& c : loaded) {
        stl.process(c, c1);
        pool_b.process(c, c2);
        flat_s.process(c, c3);
    }
    REQUIRE(c1.trades == c2.trades && c2.trades == c3.trades);
    REQUIRE(c1.traded_qty == c2.traded_qty && c2.traded_qty == c3.traded_qty);
    REQUIRE(diff_snapshots(stl.snapshot(), pool_b.snapshot(), "Stl", "Pool").empty());
    REQUIRE(diff_snapshots(stl.snapshot(), flat_s.snapshot(), "Stl", "FlatS").empty());
    std::cout << "  [PASS] CSV replay round-trip with STP (" << loaded.size() << " events)\n";
}

// ---------------------------------------------------------------------------
// 7. SpscSeqRingBuffer 64B slot + single & batch 3-thread pipeline tests
// ---------------------------------------------------------------------------
static void test_spsc_pipeline() {
    static_assert(SpscSeqRingBuffer<WireOrderMsg, 1024>::kSlotSize == 64);
    static_assert(SpscSeqRingBuffer<WireExecMsg, 1024>::kSlotSize == 64);

    // Single-threaded wrap-around + batch API check.
    {
        SpscSeqRingBuffer<uint64_t, 8> q;
        uint64_t out = 0, seq = 0;
        REQUIRE(q.empty());
        REQUIRE(!q.try_pop(out));
        for (uint64_t i = 0; i < 8; ++i) REQUIRE(q.try_push(i + 100, &seq) && seq == i + 1);
        REQUIRE(!q.try_push(999));
        for (uint64_t i = 0; i < 8; ++i) {
            REQUIRE(q.try_pop(out, &seq) && out == i + 100 && seq == i + 1);
        }
        REQUIRE(q.empty());

        // Batch wrap-around test.
        uint64_t in_b[5]  = {1, 2, 3, 4, 5};
        uint64_t out_b[8]{};
        REQUIRE(q.push_batch(in_b, 5, &seq) == 5 && seq == 9);
        REQUIRE(q.push_batch(in_b, 5, &seq) == 3 && seq == 14);
        REQUIRE(q.pop_batch(out_b, 4, &seq) == 4 && seq == 9);
        REQUIRE(out_b[0] == 1 && out_b[3] == 4);
        REQUIRE(q.pop_batch(out_b, 8, &seq) == 4 && seq == 13);
        REQUIRE(out_b[0] == 5 && out_b[1] == 1 && out_b[2] == 2 && out_b[3] == 3);
        REQUIRE(q.empty());
    }

    GeneratorConfig cfg;
    cfg.num_commands   = 150'000;
    cfg.warmup_resting = 2'000;
    cfg.seed           = 2026;
    const auto cmds = generate_l3_flow(cfg);

    FlatTickOrderBook<65536, SwissOrderMap> ref_book(cfg.base_price, 200'000);
    CountingSink ref_sink;
    for (const auto& c : cmds) ref_book.process(c, ref_sink);

    static SpscSeqRingBuffer<WireOrderMsg, 4096> in_ring;
    static SpscSeqRingBuffer<WireExecMsg, 8192>  out_ring;

    std::atomic<bool> producer_done{false};
    std::atomic<bool> engine_done{false};
    FlatTickOrderBook<65536, SwissOrderMap> pipe_book(cfg.base_price, 200'000);
    CountingSink pipe_sink;
    uint64_t in_seq_errors  = 0;
    uint64_t out_seq_errors = 0;

    std::thread consumer([&]() {
        WireExecMsg batch[32]{};
        uint64_t expected_seq = 1;
        uint64_t first_seq = 0;
        while (true) {
            const size_t n = out_ring.pop_batch(batch, 32, &first_seq);
            if (n > 0) {
                if (first_seq != expected_seq) ++out_seq_errors;
                for (size_t i = 0; i < n; ++i) {
                    if (batch[i].seq != expected_seq) ++out_seq_errors;
                    ++expected_seq;
                    pipe_sink(batch[i].report);
                }
            } else if (engine_done.load(std::memory_order_acquire) && out_ring.empty()) {
                break;
            } else {
                cpu_relax();
            }
        }
    });

    std::thread engine([&]() {
        WireOrderMsg in_batch[32]{};
        uint64_t expected_in = 1;
        uint64_t next_out_seq = 1;
        uint64_t first_seq = 0;

        auto ring_sink = [&](const ExecReport& r) {
            WireExecMsg out_msg{};
            out_msg.seq    = next_out_seq++;
            out_msg.report = r;
            while (!out_ring.try_push(out_msg)) cpu_relax();
        };

        while (true) {
            const size_t n = in_ring.pop_batch(in_batch, 32, &first_seq);
            if (n > 0) {
                if (first_seq != expected_in) ++in_seq_errors;
                for (size_t i = 0; i < n; ++i) {
                    if (in_batch[i].seq != expected_in) ++in_seq_errors;
                    ++expected_in;
                    pipe_book.process(in_batch[i].cmd, ring_sink);
                }
            } else if (producer_done.load(std::memory_order_acquire) && in_ring.empty()) {
                break;
            } else {
                cpu_relax();
            }
        }
        engine_done.store(true, std::memory_order_release);
    });

    std::thread producer([&]() {
        WireOrderMsg batch[32]{};
        uint64_t next_seq = 1;
        size_t idx = 0;
        while (idx < cmds.size()) {
            const size_t take = std::min<size_t>(32, cmds.size() - idx);
            for (size_t i = 0; i < take; ++i) {
                batch[i].cmd         = cmds[idx + i];
                batch[i].seq         = next_seq++;
                batch[i].enqueue_tsc = 0;
            }
            size_t pushed = 0;
            while (pushed < take) {
                const size_t k = in_ring.push_batch(batch + pushed, take - pushed);
                if (k == 0) cpu_relax();
                pushed += k;
            }
            idx += take;
        }
        producer_done.store(true, std::memory_order_release);
    });

    producer.join();
    engine.join();
    consumer.join();

    REQUIRE(in_seq_errors == 0 && out_seq_errors == 0);
    REQUIRE(pipe_sink.total_events == ref_sink.total_events);
    REQUIRE(pipe_sink.trades == ref_sink.trades && pipe_sink.traded_qty == ref_sink.traded_qty);
    REQUIRE(pipe_book.validate_invariants().ok);
    REQUIRE(diff_snapshots(ref_book.snapshot(), pipe_book.snapshot(), "Ref", "Pipe").empty());
    std::cout << "  [PASS] SpscSeqRingBuffer 64B-slot batched 3-thread pipeline (" << cmds.size()
              << " cmds -> " << pipe_sink.total_events << " reports, 0 seq errors)\n";
}

int main() {
    std::cout << "Running Limit Order Book & Matching Engine test suite...\n";
    test_slab_pool();
    test_order_maps();
    test_hierarchical_bitset();

    { StlOrderBook b; run_behavioral_suite(b, "StlOrderBook"); }
    { PoolCompactOrderBook<> b(10'000, 1024); run_behavioral_suite(b, "PoolCompactOrderBook"); }
    { FlatTickOrderBook<65536, OpenAddressingOrderMap> b(0, 10'000); run_behavioral_suite(b, "FlatTick<OpenAddressing>"); }
    { FlatTickOrderBook<65536, SwissOrderMap> b(0, 10'000); run_behavioral_suite(b, "FlatTick<SwissOrderMap>"); }
    { FlatTickOrderBook<65536, DirectOrderIndex> b(0, 10'000); run_behavioral_suite(b, "FlatTick<DirectOrderIndex>"); }

    test_capacity_and_bounds();
    test_zero_hot_path_allocations();
    test_differential_fuzz();
    test_csv_replay();
    test_spsc_pipeline();

    std::cout << "ALL TESTS PASSED!\n";
    return 0;
}

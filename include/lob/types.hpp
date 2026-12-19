#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace lob {

using OrderId   = uint64_t;
using Price     = int64_t;   // Integer price ticks (avoid floating-point rounding bugs)
using Quantity  = uint32_t;  // Single-order quantity (up to ~4.29B)
using TotalQty  = uint64_t;  // Aggregated level / book volume
using Timestamp = uint64_t;  // Nanoseconds or TSC ticks

inline constexpr uint32_t kNullIdx = std::numeric_limits<uint32_t>::max();
inline constexpr OrderId  kInvalidOrderId = 0;

enum class Side : uint8_t {
    Buy  = 0,
    Sell = 1
};

[[nodiscard]] constexpr Side opposite_side(Side s) noexcept {
    return (s == Side::Buy) ? Side::Sell : Side::Buy;
}

[[nodiscard]] constexpr const char* to_string(Side s) noexcept {
    return (s == Side::Buy) ? "BUY" : "SELL";
}

enum class OrderType : uint8_t {
    Limit  = 0,
    Market = 1
};

enum class TimeInForce : uint8_t {
    GTC = 0,  // Good-Til-Cancelled (rests on book)
    IOC = 1,  // Immediate-Or-Cancel (partial fill allowed, remainder cancelled)
    FOK = 2   // Fill-Or-Kill (all-or-nothing, zero book mutation if unfilled)
};

enum class CmdType : uint8_t {
    Add    = 0,
    Cancel = 1,
    Modify = 2
};

// Compact, trivially copyable inbound command (32 bytes = 2 per cache line).
struct alignas(32) OrderCommand {
    OrderId     order_id    = 0;                 // 8B
    Price       price       = 0;                 // 8B (ignored for Market / Cancel)
    Quantity    qty         = 0;                 // 4B (new qty for Modify; ignored for Cancel)
    CmdType     cmd_type    = CmdType::Add;      // 1B
    Side        side        = Side::Buy;         // 1B
    OrderType   order_type  = OrderType::Limit;  // 1B
    TimeInForce tif         = TimeInForce::GTC;  // 1B
    uint64_t    timestamp   = 0;                 // 8B (event time or enqueue TSC)
};
static_assert(sizeof(OrderCommand) == 32, "OrderCommand should be 32 bytes");
static_assert(std::is_trivially_copyable_v<OrderCommand>);

enum class ExecType : uint8_t {
    Accepted  = 0,
    Cancelled = 1,
    Modified  = 2,
    Trade     = 3,
    Expired   = 4,  // Unfilled remainder of Market / IOC / FOK
    Rejected  = 5
};

enum class RejectReason : uint8_t {
    None            = 0,
    InvalidQty      = 1,
    InvalidPrice    = 2,
    PriceOutOfRange = 3,
    DuplicateId     = 4,
    OrderNotFound   = 5,
    PoolFull        = 6,
    MapFull         = 7,
    LevelsFull      = 8,
    InvalidCommand  = 9
};

[[nodiscard]] constexpr const char* to_string(ExecType e) noexcept {
    switch (e) {
        case ExecType::Accepted:  return "ACCEPTED";
        case ExecType::Cancelled: return "CANCELLED";
        case ExecType::Modified:  return "MODIFIED";
        case ExecType::Trade:     return "TRADE";
        case ExecType::Expired:   return "EXPIRED";
        case ExecType::Rejected:  return "REJECTED";
    }
    return "UNKNOWN";
}

[[nodiscard]] constexpr const char* to_string(RejectReason r) noexcept {
    switch (r) {
        case RejectReason::None:            return "NONE";
        case RejectReason::InvalidQty:      return "INVALID_QTY";
        case RejectReason::InvalidPrice:    return "INVALID_PRICE";
        case RejectReason::PriceOutOfRange: return "PRICE_OUT_OF_RANGE";
        case RejectReason::DuplicateId:     return "DUPLICATE_ID";
        case RejectReason::OrderNotFound:   return "ORDER_NOT_FOUND";
        case RejectReason::PoolFull:        return "POOL_FULL";
        case RejectReason::MapFull:         return "MAP_FULL";
        case RejectReason::LevelsFull:      return "LEVELS_FULL";
        case RejectReason::InvalidCommand:  return "INVALID_COMMAND";
    }
    return "UNKNOWN";
}

// Compact, trivially copyable outbound execution report (32 bytes = 2 per cache line).
struct alignas(32) ExecReport {
    OrderId      order_id       = 0;                   // 8B (aggressor / target order)
    OrderId      maker_order_id = 0;                   // 8B (resting order on Trade)
    Price        price          = 0;                   // 8B (execution / limit price)
    Quantity     qty            = 0;                   // 4B (fill qty, remaining qty, or cancelled qty)
    ExecType     exec_type      = ExecType::Accepted;  // 1B
    Side         side           = Side::Buy;           // 1B
    RejectReason reject_reason  = RejectReason::None;  // 1B
    uint8_t      reserved       = 0;                   // 1B

    bool operator==(const ExecReport&) const noexcept = default;
};
static_assert(sizeof(ExecReport) == 32, "ExecReport should be 32 bytes");
static_assert(std::is_trivially_copyable_v<ExecReport>);

// Optional envelope carrying sequence and TSC metadata through SPSC queues.
// Hot 32-byte payload placed first to eliminate internal alignment padding.
struct alignas(64) WireOrderMsg {
    OrderCommand cmd{};              // offset 0..31  (32B)
    uint64_t     seq         = 0;    // offset 32..39 (8B)
    uint64_t     enqueue_tsc = 0;    // offset 40..47 (8B)
    uint8_t      pad[16]{};          // offset 48..63 (16B)
};
static_assert(sizeof(WireOrderMsg) == 64);
static_assert(std::is_trivially_copyable_v<WireOrderMsg>);

struct alignas(64) WireExecMsg {
    ExecReport report{};             // offset 0..31  (32B)
    uint64_t   seq         = 0;      // offset 32..39 (8B)
    uint64_t   enqueue_tsc = 0;      // offset 40..47 (8B)
    uint64_t   engine_tsc  = 0;      // offset 48..55 (8B)
    uint8_t    pad[8]{};             // offset 56..63 (8B)
};
static_assert(sizeof(WireExecMsg) == 64);
static_assert(std::is_trivially_copyable_v<WireExecMsg>);

// Zero-overhead execution report sinks (no virtual calls, no std::function).
struct NullSink {
    constexpr void operator()(const ExecReport&) const noexcept {}
};

struct CountingSink {
    uint64_t accepted  = 0;
    uint64_t cancelled = 0;
    uint64_t modified  = 0;
    uint64_t trades    = 0;
    uint64_t expired   = 0;
    uint64_t rejected  = 0;
    TotalQty traded_qty = 0;
    uint64_t total_events = 0;

    void operator()(const ExecReport& r) noexcept {
        ++total_events;
        switch (r.exec_type) {
            case ExecType::Accepted:  ++accepted; break;
            case ExecType::Cancelled: ++cancelled; break;
            case ExecType::Modified:  ++modified; break;
            case ExecType::Trade:     ++trades; traded_qty += r.qty; break;
            case ExecType::Expired:   ++expired; break;
            case ExecType::Rejected:  ++rejected; break;
        }
    }

    void reset() noexcept { *this = CountingSink{}; }
};

// Shared book-level configuration error / status helper.
struct TopOfBook {
    bool     has_bid  = false;
    bool     has_ask  = false;
    Price    best_bid = 0;
    Price    best_ask = 0;
    TotalQty bid_qty  = 0;
    TotalQty ask_qty  = 0;
};

struct LevelInfo {
    Price    price       = 0;
    TotalQty total_qty   = 0;
    uint32_t order_count = 0;
    bool operator==(const LevelInfo&) const noexcept = default;
};

} // namespace lob

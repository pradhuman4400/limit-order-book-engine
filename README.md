# High-Throughput Limit Order Book & Matching Engine (C++20)

A low-latency, single-threaded, deterministic in-memory exchange matching engine in C++20 designed to isolate and benchmark the exact performance impact of memory allocation, cache locality, intrusive data structures, order indexing (linear open-addressing vs. SSE2 SwissTable vs. direct array), price-level lookup, and lock-free SPSC ingress/egress queues.

> **Key Results** (i5-13420H, C++20 `-O3`): **49.01 M ops/s** (7.94× vs. STL, 32.2 ns P50, turbo clock) · **SwissOrderMap** cuts `FlatTick` mixed P50 by **1.79×** and `Add` P50 by **2.28×** vs. linear open-addressing · **0** hot-path heap allocations (verified via global `operator new` override) · **64 B** single-cache-line SPSC ring slots with batch API (+28% 3-thread throughput) · **205k-cmd / 5,790 STP** bit-for-bit differential fuzz across all 5 engine configs.

## Architecture

```mermaid
flowchart LR
    P["Producer / Feed Handler"] -->|"WireOrderMsg (64B, single-line ring slot)"| IN["SpscSeqRingBuffer (wait-free, batch API)"]
    IN --> ME["Single-Threaded Matching Engine (0 hot-path allocs)"]
    ME -->|"ExecReport (32B) via template Sink"| OUT["SpscSeqRingBuffer (wait-free, batch API)"]
    OUT --> C["Consumer / Drop Copy"]
```

### Engine Comparison

| Tier | Engine | Price Levels | Order Nodes | OrderId Index | Hot-Path Heap Allocs |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1 (Baseline)** | `StlOrderBook` | `std::map<Price, Level>` (RB-tree) | `std::list<Order>` | `std::unordered_map` | **96,574** / 102k ops |
| **2 (Mid-tier)** | `PoolCompactOrderBook` | Contiguous sorted vector (bids asc, asks desc → `back()` is TOB) | `SlabPool<OrderNode>` (32B intrusive DLL) | `OpenAddressingOrderMap` / `SwissOrderMap` | **0** |
| **3 (Hash)** | `FlatTickOrderBook<OpenAddr>` | 32B-aligned flat tick array + 3-level `HierarchicalBitset` | `SlabPool<OrderNode>` (32B intrusive DLL) | `OpenAddressingOrderMap` (backward-shift) | **0** |
| **4 (SIMD)** | `FlatTickOrderBook<Swiss>` | 32B-aligned flat tick array + 3-level `HierarchicalBitset` | `SlabPool<OrderNode>` (32B intrusive DLL) | `SwissOrderMap` (SSE2 16-wide H2 probe) | **0** |
| **5 (Direct)** | `FlatTickOrderBook<Direct>` | 32B-aligned flat tick array + 3-level `HierarchicalBitset` | `SlabPool<OrderNode>` (32B intrusive DLL) | `DirectOrderIndex` (dense sequential IDs) | **0** |

### Key Low-Latency Design Choices

- **Zero allocations on the hot path**: Pre-allocated, 64-byte-aligned `SlabPool<T>` arenas with 32-bit intrusive free-list indices (relocatable and half the width of pointers). Verified at runtime by overriding global `operator new` / `operator delete` in [test_lob.cpp](tests/test_lob.cpp) and asserting `allocs == 0` over 102,000 mixed L3 operations (including STP) across `PoolCompact`, `FlatTick<OpenAddressing>`, and `FlatTick<SwissOrderMap>`.
- **Cache-line-tight structs** (enforced via `static_assert`):
  - `OrderCommand`: **40 B** (`alignas(8)` — carries full 64-bit `timestamp` plus `uint32_t trader_id` and `StpPolicy` with zero padding waste inside `WireOrderMsg`).
  - `ExecReport`: **32 B** (2 per 64 B cache line; `kExecFlagStp` stored in `reserved`).
  - `OrderNode`: **32 B** (2 per 64 B cache line) — `tick` encodes price directly (`base_price + tick`), and `trader_id` + `StpPolicy` pack into the former padding bytes (**zero struct growth**).
  - `PriceLevel`: **32 B** (`alignas(32)` in `FlatTickOrderBook` — 2 levels per 64 B cache line, **zero cache-line splits**, shift-by-5 indexing) and **32 B** in `PoolCompactOrderBook`.
  - `WireOrderMsg` / `WireExecMsg` / `SpscSeqRingBuffer::Slot`: **64 B** (1 cache line exact — no redundant per-slot atomic sequence word).
- **O(1) price-time priority (FIFO)**: Intrusive doubly-linked lists inside each `PriceLevel` give O(1) append, O(1) pop at top-of-book, and O(1) arbitrary cancel/relink by `OrderId`. `match_against` hoists `head`, `order_count`, `lvl_qty`, and `opp_total_qty` into registers and flushes once per price level.
- **Three pluggable `OrderId` index policies** ([order_map.hpp](include/lob/order_map.hpp)):
  - `OpenAddressingOrderMap`: fast low-bias 64-bit mixer, linear probing, tombstone-free backward-shift deletion (`0.65` load factor).
  - `SwissOrderMap`: 1-byte control metadata (`128 KB` in L2 for 131k slots) with **16-wide SSE2 fingerprint probing** (`_mm_cmpeq_epi8` + `_mm_movemask_epi8`, portable scalar fallback), `0.78` load factor, Abseil-style `was_never_full` erase (avoids tombstones for runs < 16), and zero-allocation in-place compaction (`drop_deletes_in_place`).
  - `DirectOrderIndex`: single flat array load with zero hashing for dense sequential `OrderId`s.
  - All maps expose `.prefetch(id)` for hiding L2/L3 latency in feed-handler loops.
- **O(1) active-tick lookup**: `HierarchicalBitset<65536>` packs 3 levels of 64-bit summary words (8.1 KB in L1D), finding the next non-empty ask or previous non-empty bid in ≤ 3 `countr_zero` / `countl_zero` instructions.
- **UB-free tick bounds check**: `price_to_tick` uses unsigned subtraction (`uint64_t(price) - uint64_t(base_price_) >= NumTicks`) — single comparison, safe even for `INT64_MIN` / `INT64_MAX`.
- **Exact exchange order semantics**:
  - Order types: `Limit` (`GTC`, `IOC`, `FOK`), `Market`, `Cancel`, `Modify`.
  - Self-Trade Prevention (`StpPolicy`): `None`, `CancelResting`, `CancelAggressor`, `CancelBoth` (enabled when `trader_id != 0`), including exact `FOK` + `STP` pre-checks and `Modify`-reprice handling.
  - All trades execute at the **maker's** resting price in strict price-time order.
  - `Modify` rules: reducing/keeping qty at same price preserves FIFO priority in-place; increasing qty moves to tail; changing price removes, crosses aggressively, and rests remainder at tail (reusing the same node & map entry); qty `0` cancels.
  - Optional `bool TrustedUniqueIds` template policy skips duplicate-ID checks for gateways guaranteeing unique IDs.
  - Atomic capacity/bounds checks prevent partial fills from being followed by a failed rest (`PoolFull`, `MapFull`, `LevelsFull`, `PriceOutOfRange`).
- **Wait-free `SpscSeqRingBuffer`** ([spsc_ring_buffer.hpp](include/lob/spsc_ring_buffer.hpp)): Single-cache-line `64 B` slots, cache-line-isolated producer/consumer indices with cached remote indices (Rigtorp trick), monotonic sequence outputs, and both single-item (`try_push` / `try_pop`) and batched (`push_batch` / `pop_batch`) APIs.

## Project Layout

```text
.github/workflows/
  ci.yml                 # GCC + Clang Release builds, CTest, ASan/UBSan, ThreadSanitizer
include/lob/
  types.hpp              # OrderCommand (40B), ExecReport (32B), Wire*Msg (64B), StpPolicy, sinks
  slab_pool.hpp          # Fixed-capacity 32-bit intrusive free-list SlabPool<T>
  order_map.hpp          # OpenAddressingOrderMap, SwissOrderMap (SSE2), DirectOrderIndex
  bitset.hpp             # 3-level 64-bit HierarchicalBitset (O(1) next/prev active tick)
  stl_order_book.hpp     # Tier 1 baseline: std::map + std::list + std::unordered_map
  pool_compact_book.hpp  # Tier 2: SlabPool + intrusive DLL + contiguous sorted vector
  flat_tick_book.hpp     # Tier 3–5: SlabPool + 32B PriceLevel array + bitset + STP + policy map
  invariants.hpp         # L3 BookSnapshot and structural diff helpers
  spsc_ring_buffer.hpp   # Wait-free 64B-slot SpscSeqRingBuffer (single + batch APIs)
  timing.hpp             # rdtsc/rdtscp, CPUID invariant-TSC check, calibration, affinity
  replay.hpp             # make_order_cmd, synthetic L3+STP generator, CSV reader/writer
tests/
  test_lob.cpp           # Unit, Swiss compaction, STP, UB bounds, zero-alloc, fuzz, CSV, SPSC tests
src/
  bench.cpp              # 5-engine throughput, rdtsc breakdown, depth sweep, single+batch SPSC pipeline
  replay_cli.cpp         # CLI tool to generate/replay L3 CSV traces and check invariants
```

## Build & Run

Requires a C++20 compiler (`g++` 14+ / `clang++` 16+ / MSVC).

### Make (Windows MSYS2 `mingw32-make` or Linux/macOS `make`)

```bash
mingw32-make all      # or: make all
mingw32-make test     # or: make test
mingw32-make bench    # or: make bench
```

### CMake

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### CLI Options

```bash
# Benchmarks (5 engines + rdtsc P50/P99/P99.9 + depth sweep + 3-thread SPSC single/batch pipeline)
./build/lob_bench --ops 500000 --resting 20000 --spread 200 [--csv results.csv] [--no-sweep] [--no-pipeline]

# L3 Replay & Differential Invariant Checker (supports optional trader_id,stp CSV columns)
./build/lob_replay --generate trace.csv --ops 100000 --resting 5000 --seed 42
./build/lob_replay --replay trace.csv --check-every 10000
```

## Benchmark Results

Measured on **13th Gen Intel Core i5-13420H** (Windows, GCC 14.2.0 `-std=c++20 -O3 -march=native -DNDEBUG`, Invariant TSC `2.611 GHz`). All per-op `rdtsc` latencies include the raw fenced timer floor (`_mm_lfence; rdtsc` / `rdtscp; _mm_lfence`).

### A. Turbo-Clock Baseline Run (v1 — Timer Floor: 28 cycles / 10.7 ns)

Workload: 20,000 resting orders, 200-tick half-spread, 500,000 mixed L3 ops (`max_live=83,806`, `OpenAddr=2.00 MB`, `Direct=1.07 MB`).

| Engine | M ops/s | Speedup | Avg ns/op | P50 (ns) | P99 (ns) | P99.9 (ns) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. StlOrderBook (map+list)` | 6.17 | 1.00× | 162.0 | 155.5 | 820.3 | 2223.5 |
| `2. PoolCompact (vec+hash)` | 15.16 | 2.45× | 66.0 | 78.9 | 462.6 | 835.6 |
| `3. FlatTick (bitset+hash)` | 21.14 | 3.42× | 47.3 | 62.0 | 428.2 | 798.1 |
| `4. FlatTick (bitset+direct)` | **49.01** | **7.94×** | **20.4** | **32.2** | **202.2** | **504.0** |

### B. Upgraded 5-Engine & `SwissOrderMap` Comparison (v2 — same-session apples-to-apples)

> Measured with `+STP`, `40B OrderCommand`, `32B PriceLevel`, hoisted `match_against`, and `64B RingSlot`. Core clock was power-throttled during this session (**Timer Floor: 60 cycles / 23.0 ns**, ~2.1× slower than the turbo run above), so compare **relative ratios within Table B**.

Workload: 20,000 resting orders, 200-tick half-spread, 200,000 mixed L3 ops (`max_live=65,536`, `OpenAddr=2.00 MB`, `Swiss=2.13 MB`, `Direct=0.47 MB`).

| Engine | M ops/s | Speedup | Mixed P50 (ns) | Mixed P99 (ns) | Mixed P99.9 (ns) | Add P50 (ns) | Cancel P50 (ns) | Match P50 (ns) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. StlOrderBook (map+list)` | 2.68 | 1.00× | 332.4 | 1647.6 | 9389.1 | 298.0 | 421.3 | 158.6 |
| `2. PoolCompact (vec+hash)` | 9.56 | 3.56× | 186.1 | 694.0 | 3861.9 | 196.1 | 176.9 | 176.9 |
| `3. FlatTick (bitset+hash)` | 8.58 | 3.20× | 180.8 | 668.7 | 2148.5 | 162.4 | 203.7 | 197.6 |
| `4. FlatTick (bitset+swiss)` | 9.47 | 3.53× | **101.1** | **552.3** | **948.3** | **71.2** | **190.7** | **106.5** |
| `5. FlatTick (bitset+direct)` | **17.47** | **6.51×** | **65.9** | **288.8** | **617.4** | **51.3** | **82.0** | **85.0** |

#### SPSC 3-Thread Pipeline (`Producer → 64B Ring → Engine → 64B Ring → Consumer`, 500k ops, throttled session)

- **Single-item**: `3.86 M orders/sec` (`258.9 ns/order`)
- **Batched (`batch=32`)**: **`4.95 M orders/sec`** (`202.1 ns/order`, **+28.2%** sustained throughput)
- Turbo-clock single-item reference (v1): Queue→Engine `P50 = 32.6 ns / P99 = 63.2 ns`, Full Wire RTT `P50 = 184.6 ns / P99 = 549.2 ns`, sustained `9.68 M orders/sec`.

#### Key Performance Takeaways

1. **Why `SwissOrderMap` cuts `Add` P50 by 2.28× (162.4 → 71.2 ns)**: On a brand-new `OrderId`, `SwissOrderMap` checks a 16-byte slice of the 128 KB `ctrl_` array (L2-resident), sees `kEmpty`, and skips touching the 2 MB `slots_` array during duplicate probing. On `Match` and `P99.9`, it nearly halves latency (`197.6 → 106.5 ns` and `2148.5 → 948.3 ns`).
2. **Hash-table L3 residency dominates**: Over-sizing `OpenAddressingOrderMap` to total lifetime IDs (32 MB, spilling past the 12 MB L3) cut throughput from **21.14 → 14.21 M/s** and 3-thread pipeline throughput from **9.68 → 4.82 M/s** in v1. Sizing to peak concurrent live orders keeps the table at 2 MB.
3. **Batching SPSC transitions**: Amortizing the `release` store across 32-message bursts increased sustained 3-thread throughput by **+28%** in the same-session comparison.
4. **Windows jitter vs. Linux bare metal**: Dynamic laptop clock scaling (28 → 60 cy timer floor) and non-isolated OS scheduling dominate `Max` spikes; Linux runs with `isolcpus` / `nohz_full` / `SCHED_FIFO` and `perf stat` remove those artifacts.

## Verification Summary

All checks pass in `./build/lob_tests` (and GitHub Actions runs GCC/Clang Release + ASan/UBSan + TSan via [.github/workflows/ci.yml](.github/workflows/ci.yml)):
- `SlabPool` allocation, exhaustion, reuse, and free-list cycle check.
- `OpenAddressingOrderMap` (150k-op churn), `SwissOrderMap` (200k-op churn + 100k-op 74%-load stress test verifying `was_never_full` erase and zero-alloc `drop_deletes_in_place`), and `DirectOrderIndex`.
- `HierarchicalBitset` boundary word edges (63/64/65, 4095/4096/4097, 65535) and 50k-op random fuzz vs. `std::set`.
- Full behavioral + STP suite (`None`, `CancelResting`, `CancelAggressor`, `CancelBoth`, `FOK`+STP, `Modify` reprice+STP, FIFO maker-price fills, modify-down/up/reprice/qty-0, atomic rejections) across **all 5 engine configs**.
- `INT64_MIN` / `INT64_MAX` UB-free `price_to_tick` checks and `TrustedUniqueIds` smoke check.
- Zero hot-path heap allocation proof (**0** allocations on `PoolCompact`, `FlatTick<OpenAddressing>`, and `FlatTick<SwissOrderMap>` vs. **96,574** on `StlOrderBook`).
- Differential fuzz: **205,000** L3 commands producing **238,684 `ExecReport`s** and **5,790 STP events** bit-for-bit identical (plus full L3 snapshot equality and invariants) across **all 5 engines**.
- CSV replay round-trip with STP columns and 3-thread batched `SpscSeqRingBuffer` pipeline (**152,000** commands → **177,526** reports, **0** sequence errors, `kSlotSize == 64`).

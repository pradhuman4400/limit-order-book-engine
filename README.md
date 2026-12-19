# High-Throughput Limit Order Book & Matching Engine (C++20)

A low-latency, single-threaded, deterministic in-memory exchange matching engine in C++20 designed to isolate and benchmark the exact performance impact of memory allocation, cache locality, intrusive data structures, order indexing, price-level lookup, and lock-free SPSC ingress/egress queues.

> **Key Results** (i5-13420H, C++20 `-O3`): **49.01 M ops/s** (7.94× vs. STL, 32.2 ns P50) · **0** hot-path heap allocations (verified via global `operator new` override) · **184.6 ns** end-to-end 3-thread SPSC wire RTT · **205k-cmd** bit-for-bit differential fuzz across all 4 engines.

## Architecture

```mermaid
flowchart LR
    P["Producer / Feed Handler"] -->|"WireOrderMsg (64B)"| IN["SpscSeqRingBuffer (wait-free)"]
    IN --> ME["Single-Threaded Matching Engine (0 hot-path allocs)"]
    ME -->|"ExecReport (32B) via template Sink"| OUT["SpscSeqRingBuffer (wait-free)"]
    OUT --> C["Consumer / Drop Copy"]
```

### Three-Tier Engine Comparison

| Tier | Engine | Price Levels | Order Nodes | OrderId Index | Hot-Path Heap Allocs |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1 (Baseline)** | `StlOrderBook` | `std::map<Price, Level>` (RB-tree) | `std::list<Order>` | `std::unordered_map` | **97,513** / 102k ops |
| **2 (Mid-tier)** | `PoolCompactOrderBook` | Contiguous sorted vector (bids asc, asks desc → `back()` is TOB) | `SlabPool<OrderNode>` (32B intrusive DLL) | `OpenAddressingOrderMap` | **0** |
| **3 (Flagship)** | `FlatTickOrderBook` | Flat tick array + 3-level `HierarchicalBitset` (O(1) next/prev active tick) | `SlabPool<OrderNode>` (32B intrusive DLL) | `OpenAddressingOrderMap` or `DirectOrderIndex` | **0** |

### Key Low-Latency Design Choices

- **Zero allocations on the hot path**: Pre-allocated, 64-byte-aligned `SlabPool<T>` arenas with 32-bit intrusive free-list indices (relocatable and half the width of pointers). Verified at runtime by overriding global `operator new` / `operator delete` in [test_lob.cpp](tests/test_lob.cpp) and asserting `allocs == 0` over 102,000 mixed L3 operations.
- **Cache-line-tight structs** (verified with `static_assert`):
  - `OrderCommand`: **32 B** (2 per 64 B cache line), trivially copyable.
  - `ExecReport`: **32 B** (2 per 64 B cache line), trivially copyable.
  - `OrderNode`: **32 B** (2 per 64 B cache line) — in `FlatTickOrderBook`, `tick` encodes price directly (`base_price + tick`), avoiding a redundant 8 B `price` field.
  - `WireOrderMsg` / `WireExecMsg`: **64 B** (1 cache line, hot payload placed first to avoid internal padding).
  - `PriceLevel`: **24 B** in `FlatTickOrderBook` (3 MB total across 2 sides × 65,536 ticks), **32 B** in `PoolCompactOrderBook`.
- **O(1) price-time priority (FIFO)**: Intrusive doubly-linked lists inside each `PriceLevel` give O(1) append, O(1) pop at top-of-book, and O(1) arbitrary cancel/relink by `OrderId`.
- **Tombstone-free flat hash table**: `OpenAddressingOrderMap` uses SplitMix64 hashing, linear probing, and **backward-shift deletion**, so probe lengths never degrade over long-running Add/Cancel churn. Sized tightly to `max_live / 0.65` so the table stays L2/L3 cache-resident. Also provides `DirectOrderIndex` for dense sequential `OrderId`s (single array load, zero hashing).
- **O(1) active-tick lookup**: `HierarchicalBitset<65536>` packs 3 levels of 64-bit summary words (8.1 KB total — fits in L1D), finding the next non-empty ask or previous non-empty bid in ≤ 3 `countr_zero` / `countl_zero` instructions with zero scanning over sparse tick gaps.
- **Non-crossing single-probe fast path**: Resting GTC limit orders bypass `match_against` and perform a single hash insert (which simultaneously checks duplicates).
- **Exact exchange order semantics**:
  - Order types: `Limit` (`GTC`, `IOC`, `FOK`), `Market`, `Cancel`, `Modify`.
  - All trades execute at the **maker's** resting price in strict price-time order.
  - `Modify` priority rules: reducing/keeping quantity at the same price **preserves** FIFO queue priority (in-place update, zero relinking); increasing quantity at the same price **loses** priority (moves to tail); changing price **loses** priority, crosses aggressively if marketable, and rests any remainder at the tail (reusing the same pool slot and map entry); modifying quantity to `0` cancels the order.
  - `FOK` pre-checks total available crossing liquidity before mutating any state (zero fills and zero book changes if short by even 1 share).
  - Atomic capacity/bounds checks prevent partial fills from being followed by a failed rest (`PoolFull`, `MapFull`, `LevelsFull`, `PriceOutOfRange`).
- **Zero-overhead execution report sink**: Template `Sink` callable (`NullSink`, `CountingSink`, ring-buffer lambda, `VectorSink`) — no `std::function` heap allocations or virtual calls.
- **Wait-free `SpscSeqRingBuffer`**: Cache-line-isolated (`alignas(64)`) producer/consumer indices, cached remote indices (Rigtorp trick to minimize cross-core cache-line bouncing), and monotonic per-slot sequence stamps for drop/reorder detection.

## Project Layout

```text
include/lob/
  types.hpp              # Compact OrderCommand, ExecReport, Wire*Msg, sinks
  slab_pool.hpp          # Fixed-capacity 32-bit intrusive free-list SlabPool<T>
  order_map.hpp          # OpenAddressingOrderMap (backward-shift) & DirectOrderIndex
  bitset.hpp             # 3-level 64-bit HierarchicalBitset (O(1) next/prev active tick)
  stl_order_book.hpp     # Tier 1 baseline: std::map + std::list + std::unordered_map
  pool_compact_book.hpp  # Tier 2: SlabPool + intrusive DLL + contiguous sorted vector
  flat_tick_book.hpp     # Tier 3: SlabPool + intrusive DLL + flat tick array + bitset
  invariants.hpp         # L3 BookSnapshot and structural diff helpers
  spsc_ring_buffer.hpp   # Wait-free, sequence-stamped SpscSeqRingBuffer
  timing.hpp             # rdtsc/rdtscp, CPUID invariant-TSC check, calibration, affinity
  replay.hpp             # Synthetic L3 generator and CSV trace reader/writer
tests/
  test_lob.cpp           # Unit, behavioral, zero-alloc, differential fuzz, CSV, SPSC tests
src/
  bench.cpp              # Throughput, rdtsc latency breakdown, depth sweep, SPSC pipeline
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
# Benchmarks (throughput + rdtsc P50/P99/P99.9 + depth sweep + 3-thread SPSC pipeline)
./build/lob_bench --ops 500000 --resting 20000 --spread 200 [--csv results.csv] [--no-sweep] [--no-pipeline]

# L3 Replay & Differential Invariant Checker
./build/lob_replay --generate trace.csv --ops 100000 --resting 5000 --seed 42
./build/lob_replay --replay trace.csv --check-every 10000
```

## Benchmark Results

Measured on **13th Gen Intel Core i5-13420H** (Windows, GCC 14.2.0 `-std=c++20 -O3 -march=native -DNDEBUG`).
- **Invariant TSC**: YES (`2.611 GHz`, `0.383 ns/cycle`)
- **Timer floor**: `28 cycles` (`~10.7 ns` back-to-back `_mm_lfence; rdtsc` / `rdtscp; _mm_lfence`, **included raw** in per-op latencies below)
- **Workload**: 20,000 resting orders, 200-tick half-spread, 500,000 mixed L3 operations (`42%` Add, `30%` Cancel, `10%` Modify-Down, `8%` Modify-Up/Reprice, `10%` Market/IOC Match)
- **Capacity**: `max_live=83,806` concurrent orders for pools/hash tables (`OpenAddressingOrderMap` ≈ 2 MB); `max_id=280,522` for `DirectOrderIndex` (≈ 1.1 MB)

### Sustained Throughput & Mixed-L3 Tail Latency (Isolated Matching Engine)

| Engine | M ops/s | Speedup | Avg ns/op | P50 (ns) | P99 (ns) | P99.9 (ns) | Max (µs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. StlOrderBook (map+list)` | 6.17 | 1.00× | 162.0 | 155.5 | 820.3 | 2223.5 | 1655.09 |
| `2. PoolCompact (vec+hash)` | 15.16 | 2.45× | 66.0 | 78.9 | 462.6 | 835.6 | 737.30 |
| `3. FlatTick (bitset+hash)` | 21.14 | 3.42× | 47.3 | 62.0 | 428.2 | 798.1 | 1309.73 |
| `4. FlatTick (bitset+direct)` | **49.01** | **7.94×** | **20.4** | **32.2** | **202.2** | **504.0** | 946.92 |

### Per-Operation `rdtsc` Latency Breakdown (P50 / P99 / P99.9 in ns)

| Operation (samples) | STL (map+list) | PoolCompact (vec+hash) | FlatTick (bitset+hash) | FlatTick (bitset+direct) |
| :--- | :---: | :---: | :---: | :---: |
| **Add (Limit)** (209,903) | 144.8 / 424.3 / 999.6 | 75.8 / 416.7 / 723.8 | 43.7 / 339.3 / 607.4 | **25.3 / 45.2 / 147.8** |
| **Cancel** (150,195) | 192.3 / 818.0 / 3898.6 | 75.8 / 471.8 / 857.1 | 72.0 / 455.7 / 879.3 | **39.8 / 245.1 / 597.4** |
| **Modify (Down)** (49,604) | 135.6 / 695.5 / 2353.0 | 61.3 / 458.8 / 863.2 | 62.0 / 437.4 / 824.9 | **41.4 / 239.0 / 577.5** |
| **Modify (Up/Px)** (39,696) | 256.6 / 953.6 / 4244.1 | 104.2 / 499.4 / 827.2 | 72.0 / 453.4 / 871.6 | **50.6 / 253.5 / 617.3** |
| **Match (Cross)** (50,602) | 97.3 / 1416.2 / 2757.4 | 109.5 / 530.0 / 970.4 | 104.9 / 515.5 / 1050.9 | **37.5 / 200.7 / 524.7** |

### Price-Level Depth Scaling Sweep (20k resting, 200k ops)

| Active Half-Spread (ticks) | STL (M/s) | PoolCompact (M/s) | FlatTick (M/s) | Compact / STL | Flat / STL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 9.80 | 28.24 | 34.93 | 2.88× | 3.57× |
| 64 | 6.32 | 22.20 | 27.52 | 3.51× | 4.35× |
| 256 | 5.91 | 18.58 | 25.27 | 3.14× | 4.28× |
| 1024 | 4.94 | 17.38 | 26.58 | 3.52× | **5.38×** |

### End-to-End `SpscSeqRingBuffer` Pipeline (3 threads: Producer → Engine → Consumer)

- **Uncongested (1-in-flight RTT, n=50,000)**:
  - Queue → Engine (one-way): **P50 = 32.6 ns** | **P99 = 63.2 ns** | **P99.9 = 130.6 ns**
  - Full Wire RTT (Q → E → Q, same-core TSC): **P50 = 184.6 ns** | **P99 = 549.2 ns** | **P99.9 = 1319.7 ns**
- **Sustained free-running 3-thread throughput** (500k cmds → 560,503 reports):
  - **9.68 M orders/sec** (`103.3 ns/order`)

### Key Performance Takeaways

1. **Hash-table L3 residency dominates**: When `OpenAddressingOrderMap` was initially over-sized to total lifetime `OrderId`s (`2M × 16B = 32 MB`, overflowing the CPU's 12 MB L3 cache), `FlatTick (bitset+hash)` ran at **14.21 M/s** and the 3-thread pipeline at **4.82 M/s**. Sizing to peak concurrent live orders at `0.65` load (`2 MB`, L3-resident) boosted isolated throughput to **21.14 M/s** and pipeline throughput to **9.68 M/s** (**2×**).
2. **Spatial locality (`DirectOrderIndex` vs hashing)**: Hashing consecutive `OrderId`s with SplitMix64 scatters inserts randomly across 2 MB; direct indexing keeps sequential adds in the same 64 B cache line (16 entries/line), pushing `Add (Limit)` P50 from **43.7 ns → 25.3 ns** (≈ 14.6 ns net of the 10.7 ns `rdtscp` floor) and throughput to **49.01 M/s**.
3. **Serialized `rdtscp` vs out-of-order throughput**: For hash-based engines, `avg ns/op` in the tight throughput loop (47.3 ns) is noticeably lower than serialized `P50` (62.0 ns) because out-of-order execution overlaps independent L3 hash loads across iterations (memory-level parallelism), whereas `_mm_lfence` + `rdtscp` drains the pipeline between every order.
4. **OS jitter in `Max`**: Single-millisecond `Max` spikes come from running on a general-purpose Windows scheduler without isolated cores (`isolcpus` / `nohz_full` / `SCHED_FIFO` on Linux).

## Verification Summary

All checks pass in `./build/lob_tests`:
- `SlabPool` allocation, exhaustion, reuse, and free-list cycle check.
- `OpenAddressingOrderMap` (150k-op churn verifying backward-shift deletion against `std::unordered_map`) and `DirectOrderIndex`.
- `HierarchicalBitset` boundary word edges (63/64/65, 4095/4096/4097, 65535) and 50k-op random fuzz against `std::set`.
- Full behavioral suite (FIFO maker-price fills, partial sweeps, sparse gaps, modify-down/up/reprice/qty-0 priority rules, Market/IOC/FOK atomicity, duplicate/bounds/capacity rejections) across all 4 engine configurations.
- Zero hot-path heap allocation proof (`0` allocations on both `PoolCompactOrderBook` and `FlatTickOrderBook` vs `97,513` on `StlOrderBook`).
- Differential fuzz: **205,000** L3 commands producing **244,978 `ExecReport`s** bit-for-bit identical (plus full L3 snapshot equality and invariant checks) across all 4 engines.
- CSV trace round-trip and 3-thread `SpscSeqRingBuffer` pipeline (**152,000** commands → **177,526** reports, **0** sequence errors, identical book state).

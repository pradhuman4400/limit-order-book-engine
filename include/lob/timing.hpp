#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
    #include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
    #include <cpuid.h>
    #include <x86intrin.h>
#endif

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#elif defined(__linux__)
    #include <pthread.h>
    #include <sched.h>
#endif

namespace lob {

// Prevents the compiler from optimizing away computed values or reordering across.
template <typename T>
inline void do_not_optimize(const T& value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(value) : "memory");
#else
    volatile const T* p = &value;
    (void)*p;
#endif
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Raw unserialized TSC read (used inside tight pipeline loops where enqueue/dequeue
// acquire-release already establishes ordering).
[[nodiscard]] inline uint64_t rdtsc_now() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

// Fenced start timestamp: drains prior instructions before reading TSC.
[[nodiscard]] inline uint64_t rdtsc_begin() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_lfence();
    return __rdtsc();
#else
    return rdtsc_now();
#endif
}

// Serialized end timestamp: waits for measured instructions to retire before reading TSC.
[[nodiscard]] inline uint64_t rdtsc_end() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int aux = 0;
    const uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
#else
    return rdtsc_now();
#endif
}

struct CpuInfo {
    std::string brand;
    bool        has_invariant_tsc = false;
    double      tsc_ghz           = 0.0;  // TSC cycles per nanosecond
    double      ns_per_cycle      = 0.0;
    uint64_t    timer_overhead_cy = 0;    // Median back-to-back rdtsc_begin/end cost
};

[[nodiscard]] inline std::string query_cpu_brand() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0x80000000U, &eax, &ebx, &ecx, &edx) || eax < 0x80000004U) {
        return "Unknown x86_64 CPU";
    }
    char buf[49]{};
    for (unsigned int i = 0; i < 3; ++i) {
        __get_cpuid(0x80000002U + i, &eax, &ebx, &ecx, &edx);
        std::memcpy(buf + i * 16 + 0,  &eax, 4);
        std::memcpy(buf + i * 16 + 4,  &ebx, 4);
        std::memcpy(buf + i * 16 + 8,  &ecx, 4);
        std::memcpy(buf + i * 16 + 12, &edx, 4);
    }
    buf[48] = '\0';
    std::string s(buf);
    const size_t first = s.find_first_not_of(' ');
    if (first != std::string::npos) s.erase(0, first);
    const size_t last = s.find_last_not_of(' ');
    if (last != std::string::npos) s.erase(last + 1);
    return s;
#elif defined(_MSC_VER) && defined(_M_X64)
    int info[4]{};
    __cpuid(info, 0x80000000);
    if (static_cast<unsigned int>(info[0]) < 0x80000004U) {
        return "Unknown x86_64 CPU";
    }
    char buf[49]{};
    for (int i = 0; i < 3; ++i) {
        __cpuid(info, static_cast<int>(0x80000002U + i));
        std::memcpy(buf + i * 16, info, 16);
    }
    buf[48] = '\0';
    return std::string(buf);
#else
    return "Generic CPU";
#endif
}

[[nodiscard]] inline bool query_invariant_tsc() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0x80000000U, &eax, &ebx, &ecx, &edx) || eax < 0x80000007U) {
        return false;
    }
    __get_cpuid(0x80000007U, &eax, &ebx, &ecx, &edx);
    return (edx & (1U << 8)) != 0;  // APM invariant TSC bit
#elif defined(_MSC_VER) && defined(_M_X64)
    int info[4]{};
    __cpuid(info, 0x80000000);
    if (static_cast<unsigned int>(info[0]) < 0x80000007U) return false;
    __cpuid(info, 0x80000007);
    return (info[3] & (1 << 8)) != 0;
#else
    return false;
#endif
}

// Calibrates TSC ticks against std::chrono::steady_clock and measures timer floor.
[[nodiscard]] inline CpuInfo calibrate_cpu(int calibrate_ms = 200) {
    CpuInfo info;
    info.brand = query_cpu_brand();
    info.has_invariant_tsc = query_invariant_tsc();

    // Warm up timer & branch predictor.
    for (int i = 0; i < 10000; ++i) {
        const uint64_t a = rdtsc_begin();
        const uint64_t b = rdtsc_end();
        do_not_optimize(b - a);
    }

    // Measure median timer overhead.
    std::vector<uint64_t> oh;
    oh.reserve(4096);
    for (int i = 0; i < 4096; ++i) {
        const uint64_t a = rdtsc_begin();
        const uint64_t b = rdtsc_end();
        oh.push_back(b >= a ? (b - a) : 0);
    }
    std::sort(oh.begin(), oh.end());
    info.timer_overhead_cy = oh[oh.size() / 2];

    // Calibrate TSC cycles/ns.
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = rdtsc_begin();
    std::this_thread::sleep_for(std::chrono::milliseconds(calibrate_ms));
    const uint64_t c1 = rdtsc_end();
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double elapsed_cy = static_cast<double>(c1 - c0);
    if (elapsed_ns > 0.0 && elapsed_cy > 0.0) {
        info.tsc_ghz      = elapsed_cy / elapsed_ns;
        info.ns_per_cycle = elapsed_ns / elapsed_cy;
    } else {
        info.tsc_ghz      = 1.0;
        info.ns_per_cycle = 1.0;
    }
    return info;
}

// Attempts to pin the calling thread to a specific logical core.
// Returns true on success; silently returns false if unsupported or denied by OS.
inline bool pin_thread_to_core(unsigned int core_idx) noexcept {
#if defined(_WIN32)
    if (core_idx >= 64) return false;
    const DWORD_PTR mask = (DWORD_PTR{1} << core_idx);
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
#elif defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_idx, &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)core_idx;
    return false;
#endif
}

struct LatencyStats {
    size_t count   = 0;
    double mean_ns = 0.0;
    double min_ns  = 0.0;
    double p50_ns  = 0.0;
    double p90_ns  = 0.0;
    double p99_ns  = 0.0;
    double p999_ns = 0.0;
    double max_ns  = 0.0;

    uint64_t p50_cy  = 0;
    uint64_t p99_cy  = 0;
    uint64_t p999_cy = 0;
    uint64_t max_cy  = 0;
};

[[nodiscard]] inline LatencyStats compute_latency_stats(std::vector<uint64_t>& samples_cy,
                                                        double ns_per_cycle) {
    LatencyStats st;
    if (samples_cy.empty()) return st;

    std::sort(samples_cy.begin(), samples_cy.end());
    st.count = samples_cy.size();

    double sum = 0.0;
    for (uint64_t v : samples_cy) sum += static_cast<double>(v);
    st.mean_ns = (sum / static_cast<double>(st.count)) * ns_per_cycle;

    auto pct = [&](double p) -> uint64_t {
        const size_t idx = std::min(
            st.count - 1,
            static_cast<size_t>(p * static_cast<double>(st.count - 1)));
        return samples_cy[idx];
    };

    const uint64_t mn = samples_cy.front();
    st.p50_cy  = pct(0.50);
    st.p99_cy  = pct(0.99);
    st.p999_cy = pct(0.999);
    st.max_cy  = samples_cy.back();

    st.min_ns  = static_cast<double>(mn) * ns_per_cycle;
    st.p50_ns  = static_cast<double>(st.p50_cy) * ns_per_cycle;
    st.p90_ns  = static_cast<double>(pct(0.90)) * ns_per_cycle;
    st.p99_ns  = static_cast<double>(st.p99_cy) * ns_per_cycle;
    st.p999_ns = static_cast<double>(st.p999_cy) * ns_per_cycle;
    st.max_ns  = static_cast<double>(st.max_cy) * ns_per_cycle;
    return st;
}

} // namespace lob

// include/basalt/core/gpu_wait.hpp - --gpu-wait: how a host thread waits for the GPU.
//
// auto, spin, yield and block are CUDA's device schedule flags, set when the cards' contexts are made (program/cli/gpu.cpp).
// auto spins a core for the whole of every wait when cores outnumber contexts; block sleeps until the driver wakes the
// thread, which costs a few milliseconds a round. lazy keeps CUDA's own wait and sleeps first through most of a wait
// whose length the last ones foretell (core/lazy_wait.hpp): the idle core without the latency. The mode is the
// process's: set once at start, read at every wait.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "basalt/core/lazy_wait.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::core {

enum class GpuWait : int { Auto = 0, Spin, Yield, Block, Lazy };

inline bool parse_gpu_wait(const std::string& s, GpuWait& out) {
    if (s == "auto") out = GpuWait::Auto;
    else if (s == "spin") out = GpuWait::Spin;
    else if (s == "yield") out = GpuWait::Yield;
    else if (s == "block") out = GpuWait::Block;
    else if (s == "lazy") out = GpuWait::Lazy;
    else return false;
    return true;
}

namespace detail {
inline std::atomic<int> g_gpu_wait{0};
}
inline void set_gpu_wait(GpuWait w) { detail::g_gpu_wait.store((int) w, std::memory_order_relaxed); }
inline GpuWait gpu_wait() { return (GpuWait) detail::g_gpu_wait.load(std::memory_order_relaxed); }

/// cudaStreamSynchronize(s). With --gpu-wait lazy it first sleeps through most of the wait `w` foretells, then lets
/// CUDA wait for the rest, and gives `w` what the wait took. `max_ms` bounds what one wait may teach and how long a
/// sleep may be. In every other mode it is the plain call and `w` is left alone.
inline cudaError_t stream_sync(cudaStream_t s, LazyWait& w, double max_ms = 500.0) {
    if (gpu_wait() != GpuWait::Lazy) return cudaStreamSynchronize(s);
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    bool overslept = false;
    const double sleep_ms = w.sleep_ms(max_ms);
    if (sleep_ms > 0.0) {
        basalt::platform::sleep_precise((int64_t) (sleep_ms * 1000.0));
        const cudaError_t q = cudaStreamQuery(s);
        overslept = q == cudaSuccess;
        if (q == cudaErrorNotReady) (void) cudaGetLastError();   // "not ready" is no error to keep
    }
    const cudaError_t e = cudaStreamSynchronize(s);
    w.observe(std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), overslept, max_ms);
    return e;
}

}  // namespace basalt::core

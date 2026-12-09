// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    uint8_t*& p = pl.p;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = (!p && cudaMalloc(&p, basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return pl;
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) pl.p,
               i8::plane_scales(pl.p, ncols, n_in), n_in, ncols);
}

const void* w8a8_plane(const void* key, int n_in, int ncols) {
    const Plane& pl = scratch_of(key);
    return pl.n_in == n_in && pl.ncols == ncols ? pl.p : nullptr;
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    i8::Segment seg{plane, n_rows, y, n_rows, i8::plane_scales(const_cast<void*>(plane), n_out, n_in)};
    seg.row_ids = ids;
    i8::gemv_segmented(&seg, 1, n_in, pl.p, ncols, i8::Epilogue::Store, stream);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    uint8_t* act = pl.p;
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}


// ---- Adaptive 4+2+2 exact bit-planar W8A8 LM head (zero intelligence loss: bit-exact argmax & top-K) ----
// keep == 1      -> reads ONLY 4-bit hi4 plane (50% BW, ~1.1 ms)
// 2 <= keep <=64 -> reads 6-bit hi4+mid2 plane (75% BW, 5x tighter bound, ~1.5 ms)
// keep == 0      -> full exact int8 fallback
namespace {

constexpr int kVBuckets = 128;
constexpr int kVScreenBlocks = 384;
constexpr int kVChunk = 1024;

struct W8VScratch {
    float sum_x[8];
    float abs_x[8];
    float l2_x[8];
    float thr[8];
    unsigned long long top_cr[8][kVBuckets];
    float top_exact[8][kVBuckets];
    int keep;
};

struct W8HiPlan {
    uint32_t* p4 = nullptr;    // [n_out][n_in / 8]  bits 4..7 biased +8 (0..15)
    uint32_t* p2 = nullptr;    // [n_out][n_in / 16] bits 2..3 (0..3)
    float4* sw_l2 = nullptr;   // [n_out] {sw[r], l2_rem4[r], l2_rem2[r], 0}
    W8VScratch* vs = nullptr;
    int n_out = 0, n_in = 0;
};

__device__ __forceinline__ float w8v_i8_value(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn((float) acc, sa), sw);
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* ai = reinterpret_cast<int*>(addr);
    int old = *ai, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(ai, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void __launch_bounds__(256) w8v_pack_kernel(const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                       int n_out, int K, uint32_t* __restrict__ p4,
                                                       uint32_t* __restrict__ p2, float4* __restrict__ sw_l2) {
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int8_t* wr = W + (size_t) row * K;
    uint32_t* d4 = p4 + (size_t) row * (K / 8);
    uint32_t* d2 = p2 + (size_t) row * (K / 16);
    float l2_4 = 0.0f, l2_2 = 0.0f;
    for (int g16 = lane; g16 < K / 16; g16 += 32) {
        const int4 wv = *reinterpret_cast<const int4*>(wr + g16 * 16);
        const uint32_t ws[4] = {(uint32_t) wv.x, (uint32_t) wv.y, (uint32_t) wv.z, (uint32_t) wv.w};
        uint32_t out4[2] = {0u, 0u};
        uint32_t out2 = 0u;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = ws[half * 2 + (j >> 2)];
                const int wi = (int) (int8_t) ((word >> ((j & 3) * 8)) & 0xffu);
                const int u4 = wi & 15;
                const int u2 = wi & 3;
                const int m2 = (u4 >> 2) & 3;
                h[j] = ((wi - u4) >> 4) + 8;   // [0..15]
                out2 |= ((uint32_t) m2) << (2 * (half * 8 + j));
                const float d4f = (float) u4 - 7.5f;
                const float d2f = (float) u2 - 1.5f;
                l2_4 = fmaf(d4f, d4f, l2_4);
                l2_2 = fmaf(d2f, d2f, l2_2);
            }
            uint32_t pk = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (uint32_t) (h[b] & 15) | ((uint32_t) (h[b + 4] & 15) << 4);
                pk |= byte << (8 * b);
            }
            out4[half] = pk;
        }
        d4[g16 * 2] = out4[0];
        d4[g16 * 2 + 1] = out4[1];
        d2[g16] = out2;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        l2_4 += __shfl_xor_sync(0xffffffffu, l2_4, o);
        l2_2 += __shfl_xor_sync(0xffffffffu, l2_2, o);
    }
    if (lane == 0) sw_l2[row] = make_float4(sw[row], sqrtf(l2_4) * 1.0001f, sqrtf(l2_2) * 1.0001f, 0.0f);
}

__global__ void __launch_bounds__(256) w8v_prep_kernel(const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                       const int8_t* __restrict__ X, const float* __restrict__ sx,
                                                       int K, int n_out, int ncols, const int32_t* __restrict__ keep_d,
                                                       const int32_t* __restrict__ seed_tok, int n_seed,
                                                       W8VScratch* __restrict__ vs) {
    pdl_wait();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int raw_keep = keep_d ? *keep_d : 0;
    const int keep = (raw_keep >= 1 && raw_keep <= 64) ? raw_keep : 0;
    if (tid == 0) vs->keep = keep;
    if (keep == 0) return;
    for (int i = tid; i < ncols * kVBuckets; i += 256) vs->top_cr[i / kVBuckets][i % kVBuckets] = 0ull;
    if (warp >= ncols) return;
    const int t = warp;
    const int8_t* xt = X + (size_t) t * K;
    int s1 = 0, sabs = 0, s2 = 0;
    const int tok = (keep == 1 && seed_tok && t < n_seed) ? seed_tok[t] : -1;
    const bool has_seed = (tok >= 0 && tok < n_out);
    const int8_t* wr = has_seed ? (W + (size_t) tok * K) : nullptr;
    int dot_seed = 0;
    for (int off = lane * 16; off < K; off += 512) {
        const int4 av = *reinterpret_cast<const int4*>(xt + off);
        const int words[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s1 = __dp4a(words[i], 0x01010101, s1);
            s2 = __dp4a(words[i], words[i], s2);
            const int b0 = (int)(int8_t)(words[i] & 0xff);
            const int b1 = (int)(int8_t)((words[i] >> 8) & 0xff);
            const int b2 = (int)(int8_t)((words[i] >> 16) & 0xff);
            const int b3 = (int)(int8_t)((words[i] >> 24) & 0xff);
            sabs += abs(b0) + abs(b1) + abs(b2) + abs(b3);
        }
        if (has_seed) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
            dot_seed = __dp4a(wv.x, av.x, dot_seed);
            dot_seed = __dp4a(wv.y, av.y, dot_seed);
            dot_seed = __dp4a(wv.z, av.z, dot_seed);
            dot_seed = __dp4a(wv.w, av.w, dot_seed);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        sabs += __shfl_xor_sync(0xffffffffu, sabs, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        dot_seed += __shfl_xor_sync(0xffffffffu, dot_seed, o);
    }
    if (lane == 0) {
        vs->sum_x[t] = (float) s1;
        vs->abs_x[t] = (float) sabs;
        vs->l2_x[t] = sqrtf((float) s2);
        vs->thr[t] = has_seed ? w8v_i8_value(dot_seed, sx[t], sw[tok]) : -1e30f;
    }
}

__device__ __forceinline__ uint32_t spread_2b_lo2(uint32_t u, int shift) {
    const uint32_t v = u >> shift;
    return (v & 3u) | (((v >> 2) & 3u) << 8) | (((v >> 4) & 3u) << 16) | (((v >> 6) & 3u) << 24);
}

template <int T, bool SIX_BIT>
__device__ __forceinline__ void w8v_screen_body(const uint32_t* __restrict__ p4, const uint32_t* __restrict__ p2,
                                                const float4* __restrict__ sw_l2, const int4* __restrict__ s_x,
                                                int K, int n_out, const float (&sumx)[T], const float (&absx)[T],
                                                const float (&l2x)[T], const float (&sxt)[T], float* __restrict__ y,
                                                float (&best_lb)[T], float (&best_c)[T], int (&best_r)[T]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k16 = K >> 4;
    const int stride = (int) gridDim.x * 8;
    constexpr float kStep = SIX_BIT ? 4.0f : 16.0f;
    constexpr float kBias = SIX_BIT ? 126.5f : 120.5f;
    constexpr float kRem = SIX_BIT ? 1.5f : 7.5f;

    for (int row = (int) blockIdx.x * 8 + warp; row < n_out; row += stride) {
        const uint32_t* r4 = p4 + (size_t) row * (K >> 3);
        const uint32_t* r2 = SIX_BIT ? (p2 + (size_t) row * (K >> 4)) : nullptr;
        int acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0;
        for (int g32 = lane; g32 < (K >> 5); g32 += 32) {
            const uint4 pk4 = __ldcs(reinterpret_cast<const uint4*>(r4) + g32);
            uint2 pk2{0u, 0u};
            if constexpr (SIX_BIT) pk2 = __ldcs(reinterpret_cast<const uint2*>(r2) + g32);
            int h0, h1, h2, h3, h4, h5, h6, h7;
            if constexpr (!SIX_BIT) {
                h0 = (int) (pk4.x & 0x0f0f0f0fu);        h1 = (int) ((pk4.x >> 4) & 0x0f0f0f0fu);
                h2 = (int) (pk4.y & 0x0f0f0f0fu);        h3 = (int) ((pk4.y >> 4) & 0x0f0f0f0fu);
                h4 = (int) (pk4.z & 0x0f0f0f0fu);        h5 = (int) ((pk4.z >> 4) & 0x0f0f0f0fu);
                h6 = (int) (pk4.w & 0x0f0f0f0fu);        h7 = (int) ((pk4.w >> 4) & 0x0f0f0f0fu);
            } else {
                h0 = (int) (((pk4.x & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.x, 0));
                h1 = (int) ((((pk4.x >> 4) & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.x, 8));
                h2 = (int) (((pk4.y & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.x, 16));
                h3 = (int) ((((pk4.y >> 4) & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.x, 24));
                h4 = (int) (((pk4.z & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.y, 0));
                h5 = (int) ((((pk4.z >> 4) & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.y, 8));
                h6 = (int) (((pk4.w & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.y, 16));
                h7 = (int) ((((pk4.w >> 4) & 0x0f0f0f0fu) << 2) | spread_2b_lo2(pk2.y, 24));
            }
            const int x16 = g32 << 1;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 a0 = s_x[t * k16 + x16];
                const int4 a1 = s_x[t * k16 + x16 + 1];
                acc[t] = __dp4a(h0, a0.x, acc[t]);
                acc[t] = __dp4a(h1, a0.y, acc[t]);
                acc[t] = __dp4a(h2, a0.z, acc[t]);
                acc[t] = __dp4a(h3, a0.w, acc[t]);
                acc[t] = __dp4a(h4, a1.x, acc[t]);
                acc[t] = __dp4a(h5, a1.y, acc[t]);
                acc[t] = __dp4a(h6, a1.z, acc[t]);
                acc[t] = __dp4a(h7, a1.w, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
        if (lane == 0) {
            const float4 sl = __ldcs(sw_l2 + row);
            const float wr_s = sl.x;
            const float lr = SIX_BIT ? sl.z : sl.y;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float sc = sxt[t] * wr_s;
                const float c = sc * (kStep * (float) acc[t] - kBias * sumx[t]);
                const float hw = fabsf(sc) * fminf(kRem * absx[t], lr * l2x[t]) * 1.0001f + 1e-4f;
                y[(size_t) t * n_out + row] = c + hw;
                const float lb = c - hw;
                if (lb > best_lb[t]) best_lb[t] = lb;
                if (c > best_c[t]) { best_c[t] = c; best_r[t] = row; }
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) w8v_screen_kernel(const uint32_t* __restrict__ p4, const uint32_t* __restrict__ p2,
                                                         const float4* __restrict__ sw_l2, const int8_t* __restrict__ X,
                                                         const float* __restrict__ sx, int K, int n_out,
                                                         float* __restrict__ y, W8VScratch* __restrict__ vs) {
    const int keep = vs->keep;
    if (keep == 0) return;
    extern __shared__ __align__(16) int4 s_x[];
    __shared__ float s_lb[8][T];
    __shared__ float s_c[8][T];
    __shared__ int s_r[8][T];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k16 = K >> 4;
    const int4* x4 = reinterpret_cast<const int4*>(X);
    for (int i = tid; i < T * k16; i += 256) s_x[i] = x4[i];
    __syncthreads();

    float sumx[T], absx[T], l2x[T], sxt[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        sumx[t] = vs->sum_x[t];
        absx[t] = vs->abs_x[t];
        l2x[t] = vs->l2_x[t];
        sxt[t] = sx[t];
    }
    float best_lb[T], best_c[T];
    int best_r[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { best_lb[t] = -1e30f; best_c[t] = -1e30f; best_r[t] = -1; }

    if (keep == 1)
        w8v_screen_body<T, false>(p4, p2, sw_l2, s_x, K, n_out, sumx, absx, l2x, sxt, y, best_lb, best_c, best_r);
    else
        w8v_screen_body<T, true>(p4, p2, sw_l2, s_x, K, n_out, sumx, absx, l2x, sxt, y, best_lb, best_c, best_r);

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) { s_lb[warp][t] = best_lb[t]; s_c[warp][t] = best_c[t]; s_r[warp][t] = best_r[t]; }
    }
    __syncthreads();
    if (tid < T) {
        const int t = tid;
        float mlb = s_lb[0][t], mc = s_c[0][t];
        int mr = s_r[0][t];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_lb[w][t] > mlb) mlb = s_lb[w][t];
            if (s_c[w][t] > mc) { mc = s_c[w][t]; mr = s_r[w][t]; }
        }
        if (keep == 1 && mlb > vs->thr[t]) atomicMaxFloat(&vs->thr[t], mlb);
        if (mr >= 0) {
            const int bucket = (int) blockIdx.x & (kVBuckets - 1);
            const unsigned long long packed = ((unsigned long long) float_to_ordered(mc) << 32) | (unsigned long long) (uint32_t) mr;
            if (packed > vs->top_cr[t][bucket]) atomicMax(&vs->top_cr[t][bucket], packed);
        }
    }
}

__global__ void __launch_bounds__(256) w8v_seed_top_eval_kernel(const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                                const int8_t* __restrict__ X, const float* __restrict__ sx,
                                                                int K, int n_out, int ncols, W8VScratch* __restrict__ vs) {
    const int keep = vs->keep;
    if (keep == 0) return;
    const int gwarp = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (keep == 1) {
        if (gwarp >= ncols) return;
        const int t = gwarp;
        unsigned long long best = 0ull;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long v = vs->top_cr[t][lane + i * 32];
            if (v > best) best = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, o);
            if (other > best) best = other;
        }
        const int row = (int) (best & 0xffffffffu);
        if (best == 0ull || row < 0 || row >= n_out) return;
        const int8_t* wr = W + (size_t) row * K;
        const int8_t* xt = X + (size_t) t * K;
        int sum = 0;
        for (int off = lane * 16; off < K; off += 512) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
            const int4 av = *reinterpret_cast<const int4*>(xt + off);
            sum = __dp4a(wv.x, av.x, sum);
            sum = __dp4a(wv.y, av.y, sum);
            sum = __dp4a(wv.z, av.z, sum);
            sum = __dp4a(wv.w, av.w, sum);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            const float exact = w8v_i8_value(sum, sx[t], sw[row]);
            if (exact > vs->thr[t]) vs->thr[t] = exact;
        }
        return;
    }
    if (gwarp >= kVBuckets) return;
    const int b = gwarp;
    for (int t = 0; t < ncols; ++t) {
        const unsigned long long pk = vs->top_cr[t][b];
        const int row = (int) (pk & 0xffffffffu);
        if (pk == 0ull || row < 0 || row >= n_out) {
            if (lane == 0) vs->top_exact[t][b] = -1e30f;
            continue;
        }
        const int8_t* wr = W + (size_t) row * K;
        const int8_t* xt = X + (size_t) t * K;
        int sum = 0;
        for (int off = lane * 16; off < K; off += 512) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
            const int4 av = *reinterpret_cast<const int4*>(xt + off);
            sum = __dp4a(wv.x, av.x, sum);
            sum = __dp4a(wv.y, av.y, sum);
            sum = __dp4a(wv.z, av.z, sum);
            sum = __dp4a(wv.w, av.w, sum);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) vs->top_exact[t][b] = w8v_i8_value(sum, sx[t], sw[row]);
    }
}

__global__ void __launch_bounds__(256) w8v_seed_top_kth_kernel(int ncols, W8VScratch* __restrict__ vs) {
    const int keep = vs->keep;
    if (keep <= 1) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= ncols) return;
    const int t = warp;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = vs->top_exact[t][lane + i * 32];
    float kth = -1e30f;
    for (int step = 0; step < keep; ++step) {
        float lmax = v[0];
        int lidx = 0;
#pragma unroll
        for (int i = 1; i < 4; ++i) if (v[i] > lmax) { lmax = v[i]; lidx = i; }
        float gmax = lmax;
        int glane = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, gmax, o);
            const int ol = __shfl_xor_sync(0xffffffffu, glane, o);
            if (om > gmax || (om == gmax && ol < glane)) { gmax = om; glane = ol; }
        }
        kth = gmax;
        if (lane == glane) v[lidx] = -1e30f;
    }
    if (lane == 0) vs->thr[t] = kth;
}

template <int T>
__global__ void __launch_bounds__(256) w8v_exact_kernel(const int8_t* __restrict__ W, const float* __restrict__ sw,
                                                        const int8_t* __restrict__ X, const float* __restrict__ sx,
                                                        int K, int n_out, float* __restrict__ y, W8VScratch* __restrict__ vs) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * kVChunk;
    const int r1 = min(n_out, r0 + kVChunk);
    if (r0 >= r1) return;
    if (vs->keep == 0) {
        for (int row = r0 + warp; row < r1; row += 8) {
            const int8_t* wr = W + (size_t) row * K;
            int sum[T];
#pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = 0;
            for (int off = lane * 16; off < K; off += 512) {
                const int4 wv = __ldcs(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int4 av = *reinterpret_cast<const int4*>(X + (size_t) t * K + off);
                    sum[t] = __dp4a(wv.x, av.x, sum[t]);
                    sum[t] = __dp4a(wv.y, av.y, sum[t]);
                    sum[t] = __dp4a(wv.z, av.z, sum[t]);
                    sum[t] = __dp4a(wv.w, av.w, sum[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
            if (lane < T) {
                int s = sum[0];
#pragma unroll
                for (int t = 1; t < T; ++t) if (lane == t) s = sum[t];
                y[(size_t) lane * n_out + row] = w8v_i8_value(s, sx[lane], sw[row]);
            }
        }
        return;
    }
    __shared__ uint32_t list[kVChunk];
    __shared__ int cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    float thr[T];
#pragma unroll
    for (int t = 0; t < T; ++t) thr[t] = vs->thr[t];
    for (int i = tid; i < r1 - r0; i += 256) {
        uint32_t m = 0u;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (!(y[(size_t) t * n_out + r0 + i] < thr[t])) m |= 1u << t;
        }
        if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | (m << 16);
    }
    __syncthreads();
    const int n = cnt;
    for (int idx = warp; idx < n; idx += 8) {
        const uint32_t entry = list[idx];
        const int row = r0 + (int) (entry & 0xffffu);
        const uint32_t mask = entry >> 16;
        const int8_t* wr = W + (size_t) row * K;
        int sum[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = 0;
        for (int off = lane * 16; off < K; off += 512) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    const int4 av = *reinterpret_cast<const int4*>(X + (size_t) t * K + off);
                    sum[t] = __dp4a(wv.x, av.x, sum[t]);
                    sum[t] = __dp4a(wv.y, av.y, sum[t]);
                    sum[t] = __dp4a(wv.z, av.z, sum[t]);
                    sum[t] = __dp4a(wv.w, av.w, sum[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if ((mask >> t) & 1u) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
                if (lane == 0) y[(size_t) t * n_out + row] = w8v_i8_value(sum[t], sx[t], sw[row]);
            }
        }
    }
}

W8HiPlan& hi_plan_of(const void* plane, int n_out, int n_in) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, W8HiPlan> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    W8HiPlan& hp = all[{dev, plane}];
    if (hp.p4 != nullptr) return hp;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const size_t b4 = (size_t) n_out * (size_t) (n_in / 8) * sizeof(uint32_t);
    const size_t b2 = (size_t) n_out * (size_t) (n_in / 16) * sizeof(uint32_t);
    bool ok = cudaMalloc(&hp.p4, b4) == cudaSuccess &&
              cudaMalloc(&hp.p2, b2) == cudaSuccess &&
              cudaMalloc(&hp.sw_l2, (size_t) n_out * sizeof(float4)) == cudaSuccess &&
              cudaMalloc(&hp.vs, sizeof(W8VScratch)) == cudaSuccess &&
              cudaMemset(hp.vs, 0, sizeof(W8VScratch)) == cudaSuccess;
    if (ok) {
        const float* sw = basalt::prefill::i8::plane_scales(const_cast<void*>(plane), n_out, n_in);
        w8v_pack_kernel<<<(unsigned) ((n_out + 7) / 8), 256, 0, 0>>>((const int8_t*) plane, sw, n_out, n_in, hp.p4, hp.p2, hp.sw_l2);
        ok = cudaStreamSynchronize(0) == cudaSuccess;
    }
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (!ok) {
        basalt::log::error("basalt", "w8a8_vhead: hi-plane init failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    hp.n_out = n_out;
    hp.n_in = n_in;
    return hp;
}

template <int T>
void launch_w8v(const W8HiPlan& hp, const void* plane, int n_in, int n_out, const uint8_t* act,
                const int32_t* keep_d, const int32_t* seed_tok, int n_seed, float* y, cudaStream_t s) {
    namespace i8 = basalt::prefill::i8;
    const float* sw = i8::plane_scales(const_cast<void*>(plane), n_out, n_in);
    const float* sx = i8::plane_scales(const_cast<uint8_t*>(act), T, n_in);
    const size_t smem = (size_t) T * (size_t) n_in;
    launch_pdl(w8v_prep_kernel, dim3(1), dim3(256), 0, s, (const int8_t*) plane, sw, (const int8_t*) act, sx,
               n_in, n_out, T, keep_d, seed_tok, n_seed, hp.vs);
    w8v_screen_kernel<T><<<kVScreenBlocks, 256, smem, s>>>(hp.p4, hp.p2, hp.sw_l2, (const int8_t*) act, sx,
                                                           n_in, n_out, y, hp.vs);
    w8v_seed_top_eval_kernel<<<16, 256, 0, s>>>((const int8_t*) plane, sw, (const int8_t*) act, sx, n_in, n_out, T, hp.vs);
    w8v_seed_top_kth_kernel<<<1, 256, 0, s>>>(T, hp.vs);
    w8v_exact_kernel<T><<<(unsigned) ((n_out + kVChunk - 1) / kVChunk), 256, 0, s>>>((const int8_t*) plane, sw, (const int8_t*) act, sx,
                                                                                     n_in, n_out, y, hp.vs);
}

}  // namespace

void w8a8_vhead(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, const int32_t* keep_d,
                const int32_t* seed_tok, int n_seed, float* y, void* stream) {
    if (ncols < 1 || ncols > 8 || (n_in & 31) != 0 || keep_d == nullptr) {
        w8a8_head(plane, n_in, n_out, x_q8_1, ncols, y, stream);
        return;
    }
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_vhead: no int8 plane quantized for this activation buffer");
        std::exit(1);
    }
    const W8HiPlan& hp = hi_plan_of(plane, n_out, n_in);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: launch_w8v<1>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 2: launch_w8v<2>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 3: launch_w8v<3>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 4: launch_w8v<4>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 5: launch_w8v<5>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 6: launch_w8v<6>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        case 7: launch_w8v<7>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
        default: launch_w8v<8>(hp, plane, n_in, n_out, pl.p, keep_d, seed_tok, n_seed, y, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels

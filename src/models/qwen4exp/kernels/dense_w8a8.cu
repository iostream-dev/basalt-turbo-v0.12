// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/i8p.cuh"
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
constexpr int kVheadIn = i8p::kIn;
// A 32/64-row MMA view follows the ordinary activation codes and their scales in the existing scratch.
constexpr int kMmaViewOffset = 64 * kVheadIn + 256;
static_assert(kVheadIn == 2048);
static_assert(kMmaViewOffset + 64 * kVheadIn <= kMaxTok * kMaxIn);

// prefill/i8_gemm's epilogue (i8_value): the int32 sum, then the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn((float) acc, sa), sw);
}

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_launch_dependents();   // the head's blocks start, its first weight rows load, while this rounds the window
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
        const uint32_t packed = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = packed;
        if ((ncols == 32 || ncols == 64) && n_in == kVheadIn) {
            const int tile = i / 128, j = (i / 8) % 4, sub = (i / 32) % 4;
            const int off = ((tile * 4 + j) * ncols + tok) * 4 + sub;
            reinterpret_cast<uint32_t*>(xo + kMmaViewOffset)[2 * off + (i / 4) % 2] = packed;
        }
    }
}

// One 32-value block b (0..63) of row `row` in the 32-row superblock i8p bit-plane layout (i8p.cuh):
// nib_at(row, b) (16 B), top_at(row, b) (8 B), low_at(row, b) (8 B).
// Across sub=0..3 (b = k*4 + sub), the four lanes of a quad read contiguous 64 B / 32 B / 32 B runs.
struct I8pHeadTile {
    i8p::Block blk;
    __device__ __forceinline__ void fetch(const uint8_t* __restrict__ codes, int row, int b) {
        blk.nib = __ldcs(reinterpret_cast<const uint4*>(codes + i8p::nib_at(row, b)));
        blk.top = __ldcs(reinterpret_cast<const uint2*>(codes + i8p::top_at(row, b)));
        blk.low = __ldcs(reinterpret_cast<const uint2*>(codes + i8p::low_at(row, b)));
    }
    __device__ __forceinline__ uint2 decode(int j) const {
        const uint32_t nw[4] = {blk.nib.x, blk.nib.y, blk.nib.z, blk.nib.w};
        const uint32_t tw = j < 2 ? blk.top.x : blk.top.y;
        const uint32_t lw = j < 2 ? blk.low.x : blk.low.y;
        int v0, v1;
        q80p::codes(nw[j], tw, lw, j, v0, v1);
        return make_uint2((uint32_t) v0, (uint32_t) v1);
    }
};

// A warp scores sixteen rows for all columns directly from i8p bit planes. The two K operands use
// the same (tile=k, sub=lane&3, quarter=j) permutation within each 128-value tile. Every dot stays
// exact in int32 until the i8_value epilogue (bitwise identical to i8p_head).
// xo and xs are producer outputs from w8a8_quantize_kernel: plain loads (no __restrict__ / __ldg)
// after pdl_wait(); codes (p+0) and scales (p+8) are immutable packed weights.
template <int NC>
__global__ void __launch_bounds__(256, 2) w8a8_vhead_mma(
    const uint8_t* __restrict__ codes, const float* __restrict__ scales,
    const int8_t* xo, const float* xs, int ld_y, float* __restrict__ y) {
    const auto* act = reinterpret_cast<const uint2*>(xo + kMmaViewOffset);
    const int tid = (int) threadIdx.x, lane = tid & 31, group = lane >> 2, sub = lane & 3;
    const int r = ((int) blockIdx.x * 8 + (tid >> 5)) * 16 + group;
    int d[NC / 8][4] = {};
    pdl_wait();
#pragma unroll 2
    for (int k = 0; k < kVheadIn / 128; ++k) {
        const int blk = k * 4 + sub;
        I8pHeadTile a, b;
        a.fetch(codes, r, blk);
        b.fetch(codes, r + 8, blk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 x = a.decode(j), z = b.decode(j);
#pragma unroll
            for (int c = 0; c < NC / 8; ++c) {
                const uint2 t = act[(k * 4 + j) * NC * 4 + c * 32 + lane];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[c][0]), "+r"(d[c][1]), "+r"(d[c][2]), "+r"(d[c][3])
                    : "r"(x.x), "r"(z.x), "r"(x.y), "r"(z.y), "r"(t.x), "r"(t.y));
            }
        }
    }
    const float sc0 = __ldg(scales + r), sc1 = __ldg(scales + r + 8);
#pragma unroll
    for (int c = 0; c < NC / 8; ++c) {
        const int t = c * 8 + 2 * sub;
        const float sa0 = xs[t], sa1 = xs[t + 1];
        float* y0 = y + (size_t) t * (size_t) ld_y + r;
        y0[0] = i8_value(d[c][0], sa0, sc0);
        y0[(size_t) ld_y] = i8_value(d[c][1], sa1, sc0);
        y0[8] = i8_value(d[c][2], sa0, sc1);
        y0[(size_t) ld_y + 8] = i8_value(d[c][3], sa1, sc1);
    }
    pdl_launch_dependents();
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

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

const void* w8a8_act(const void* key, int n_in, int ncols) {
    const Plane& pl = scratch_of(key);
    if (pl.p == nullptr || pl.n_in != n_in || ncols < 1 || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    return pl.p;
}

bool w8a8_vhead_full_supported(int n_in, int n_rows, int ncols) noexcept {
    return n_in == kVheadIn && n_rows > 0 && (n_rows % 128) == 0 && (ncols == 32 || ncols == 64);
}

void w8a8_vhead_full_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                           int ld_y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    if (!w8a8_vhead_full_supported(n_in, n_rows, ncols) || n_out < n_rows || ld_y < n_rows || !planes || !y) {
        basalt::log::error("basalt",
                           "w8a8_vhead_full_slice: unsupported shape (n_in %d, n_out %d, n_rows %d, ld_y %d, ncols %d)",
                           n_in, n_out, n_rows, ld_y, ncols);
        std::exit(1);
    }
    const void* act = w8a8_act(x_key, n_in, ncols);
    const auto s = (cudaStream_t) stream;
    const auto* codes = static_cast<const uint8_t*>(planes);
    const float* scales = i8::plane_scales(const_cast<void*>(planes), n_out, n_in);
    const auto* xo = static_cast<const int8_t*>(act);
    const float* xs = i8::plane_scales(const_cast<void*>(act), ncols, n_in);
    const dim3 grid((unsigned) (n_rows / 128));
    if (ncols == 64) {
        launch_pdl(w8a8_vhead_mma<64>, grid, dim3(256), 0, s, codes, scales, xo, xs, ld_y, y);
    } else {
        launch_pdl(w8a8_vhead_mma<32>, grid, dim3(256), 0, s, codes, scales, xo, xs, ld_y, y);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead_full_slice: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_vhead_full(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream) {
    w8a8_vhead_full_slice(planes, n_in, n_out, n_out, x_key, ncols, y, n_out, stream);
}

}  // namespace basalt::kernels

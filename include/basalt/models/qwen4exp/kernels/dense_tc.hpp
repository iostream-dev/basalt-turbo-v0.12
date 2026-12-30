// include/basalt/models/qwen4exp/kernels/dense_tc.hpp - dense projections of a verify window on int8 tensor cores.
//
// y[c][r] = sum over the row's 32-value blocks of the format's float term on the block's exact integer dot with
// column c's q8_1 codes (mma.sync, 16 rows x 8 columns per tile).  Terms per block:
//   Q4_K / Q5_K   d8 * (d * sc * dot - dmin * m * sum)      (sum: the block's q8_1 code sum)
//   Q6_K          d * d8 * (sc0 * dot0 + sc1 * dot1)        (the two 16-value halves)
//   IQ4_XS        d * d8 * (ls - 32) * dot
//   IQ3_S         d * d8 * (1 + 2 * sc) * dot
//   Q3_K          d * d8 * ((sc0 - 32) * dot0 + (sc1 - 32) * dot1)   (the two 16-value halves)
//   Q2_0          d * d8 * dot                              (d per 64 values)
//   Q8_0          d * d8 * dot                              (the block's int32 dot is exact)
// The terms are the native kernels' math with fewer roundings, not their bits.  Every column is summed in one order
// fixed by the shape (n_in, n_out) alone, so a column's value does not depend on how many columns ride along or where
// it sits.
//
// Weights are the GGUF row-major blocks; x_q8_1 holds ncols (1..8) columns of n_in / 32 q8_1 blocks.  n_in must be a
// multiple of 512, x_q8_1 16-byte aligned.  Needs thread-block clusters.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

bool dense_tc_supported(int ggml_type, int n_in) noexcept;
/// The same for this call's shape and weights (non-null, 4-byte aligned weights, n_out >= 1).
bool dense_tc_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

void dense_tc(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

/// The kernel dense_tc takes for a shape, which fixes the order a row's sum is added in (a fused kernel that reproduces
/// one of them, as the mid chain's output projection does, has these bits only where dense_tc takes that one): one, a
/// block per 16-row tile; tile, whole tiles two at a time in shared memory; split2 / split1, 512-value chunks over two
/// warp groups or one; none, dense_tc does not take the shape.
enum class DenseTcLayout { none, one, tile, split2, split1 };
DenseTcLayout dense_tc_layout(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

/// Two projections of one input in one launch (whole 16-row tiles, the first matrix's then the second's; types as
/// above): each output is bitwise the same for every ncols and column.
bool dense_tc_pair_supported(int type0, int type1, int n_in) noexcept;
void dense_tc_pair(int type0, const void* w0, float* y0, int n_out0, int type1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream);

/// The pair's options (bits): 2 each warp's x fragments in registers across its tiles (n_in <= 3072; the same sums),
/// 4 two warp-sum buffers where one block per SM, 16 the hc read before the GDN qkv+z pair lets the pair in at its
/// start, so the pair's blocks stage their first tiles on the SMs the read leaves.
int dense_tc_pair_mask();

/// One pass over int8-row weights for a window of any width (dense_sk.cu; past eight tokens on tensor cores): a warp a row,
/// y[t * n_out + r] the row's dot with token t's q8_1 row times the row's scale, the same bits for a token in any window.
/// w1 null: one matrix.  Not bit-stable against dense_tc.
bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept;
void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream);
struct DenseSkMmaPlan {
    int bm = 0, bn = 0, st = 0;   // zero when falling back to dense_sk<1..8>
    bool rows_on_x = false;
};
/// The wide MMA tile (BM, BN, ST) dense_sk picks for this shape, alignment, and SM count.
DenseSkMmaPlan dense_sk_mma_plan(int n_in, int ncols, int n_out0, int n_out1, const void* x, int sms,
                                 bool discrete = false) noexcept;

/// Wide-window Q8_0 projections (dense_sk_q8.cu; past eight tokens on tensor cores): matches dense_tc's layout tree
/// bit for bit.  w1 null: one matrix.
bool dense_sk_q8_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1,
                           const void* x) noexcept;
void dense_sk_q8(DenseTcLayout layout, const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1,
                 const void* x_q8_1, int n_in, int ncols, void* stream);

/// The window's activation rows (n_in floats each) quantized once to a per-token int8 plane kept for `key` (the q8_1
/// buffer the W8A8 head names: i8p_head.hpp reads that plane).  For ncols == 32 or 64 and n_in == 2048, also writes
/// the permuted MMA view for w8a8_vhead_full inside the existing scratch buffer.
void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream);
/// The bytes of a row-scaled int8 plane of n_out rows of n_in.
std::size_t w8a8_plane_bytes(long long n_out, int n_in);
/// The plane w8a8_quantize allocated for `key` (codes [ncols][n_in], then the column scales); validates that `key` was
/// quantized for `n_in` and `ncols` fits the scratch capacity (1..1024), so replayed CUDA Graphs with another last
/// capture width do not trip a host-side ncols mismatch.
const void* w8a8_act(const void* key, int n_in, int ncols);
/// Whether w8a8_vhead_full / w8a8_vhead_full_slice covers this shape (n_in == 2048, n_rows > 0 and multiple of 128,
/// ncols == 32 or 64) on the single-pass int8 tensor-core MMA tile (w8a8_vhead_mma<32|64>).
bool w8a8_vhead_full_supported(int n_in, int n_rows, int ncols) noexcept;
/// Single-pass full-vocabulary int8 head on tensor cores (w8a8_vhead_mma<32|64>) over i8p-packed bit planes
/// (`planes`, n_out rows of n_in == 2048) for ncols == 32 or 64 columns quantized by w8a8_quantize for `x_key`.
/// Bitwise identical to i8p_head (exact int32 dot + prefill/i8_gemm i8_value epilogue).
void w8a8_vhead_full(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream);
/// The same over the first `n_rows` rows (multiple of 128) of an `n_out`-row i8p plane (`y[t * ld_y + r]`).
void w8a8_vhead_full_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                           int ld_y, void* stream);

/// The 16-byte aligned `bytes` at w into L2 (bulk prefetches), as a kernel on the stream that lets the next kernel in
/// at once and ends after the kernel before it.
void dense_tc_l2_prefetch(const void* w, std::size_t bytes, void* stream);

/// Which verify projections take dense_tc for every window width (bits): 1 GDN qkv, 2 GDN z, 4 GDN out, 8 QSA q,
/// 16 QSA out, 32 QSA k/v.
int dense_tc_mask();
/// The weight types dense_tc takes: Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, Q3_K, Q2_0, Q8_0.
bool dense_tc_type_on(int ggml_type) noexcept;

}  // namespace basalt::kernels

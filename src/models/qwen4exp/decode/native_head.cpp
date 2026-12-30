#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

NativeHead::~NativeHead() {
    if (i8p_) cudaFree(i8p_);
    if (vproxy_) cudaFree(vproxy_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
}

bool NativeHead::plan_form(const std::vector<std::string>& shards, const ModelFile& mf, Form& out, std::string& err) {
    out = Form{};
    if (const Json* rec = mf.meta().get("head_i8")) {   // the int8 rows, the head's only form
        const Json *in = rec->get("in"), *n = rec->get("out");
        if (in == nullptr || n == nullptr) {
            err = "native head: meta.head_i8 has no shape";
            return false;
        }
        out.weight_bytes = basalt::kernels::w8a8_plane_bytes((long long) n->u64(), (int) in->u64());
        out.n_out = (int64_t) n->u64();
        out.i8 = true;
        return true;
    }
    try {
        const basalt::GgufModel model(shards);
        const basalt::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        const int n_in = (int) tensor->shape[0], n_out = (int) tensor->shape[1];
        out.weight_bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, n_in, n_out);
        out.n_out = n_out;
        out.type = (int) tensor->type;
        if (out.type == 14 && basalt::kernels::q6k_vhead_supported(n_in, n_out, 1))
            out.vproxy_bytes = basalt::kernels::q6k_vproxy_bytes(n_in, (int64_t) n_out);
        out.planes = out.type == 8 && basalt::kernels::q80p_supported(n_in, 1);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out,
                      LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    if (mf.meta().get("head_i8") != nullptr) return load_i8(mf, n_in, n_out, reads, err);
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const basalt::TensorInfo* tensor = model.find("output.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, basalt::kernels::native_q8_1_bytes((int) n_in, 1));
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path(), gguf.file());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && basalt::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (cudaMalloc(&vproxy_, basalt::kernels::q6k_vproxy_bytes((int) n_in, n_out)) != cudaSuccess) vproxy_ = nullptr;
            cudaGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

NativeHead::Form NativeHead::form() const {
    Form f;
    f.weight_bytes = bytes_;
    f.vproxy_bytes = vproxy_ != nullptr ? basalt::kernels::q6k_vproxy_bytes(n_in_, (int64_t) n_out_) : 0;
    f.n_out = n_out_;
    f.type = type_;
    f.i8 = i8p_ != nullptr;
    f.planes = planes_planned();
    return f;
}

bool NativeHead::planes_planned() const { return loaded() && type_ == 8 && basalt::kernels::q80p_supported(n_in_, 1); }

bool NativeHead::load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    const Json* rec = mf.meta().get("head_i8");
    const Json *in = rec->get("in"), *out = rec->get("out"), *so = rec->get("scales_offset");
    const FileRange r = mf.range("head_i8");
    if (in == nullptr || out == nullptr || so == nullptr || r.empty() || (int64_t) in->u64() != n_in ||
        (int64_t) out->u64() != n_out || !basalt::kernels::i8p_supported((int) n_in) || n_out % 128 != 0) {
        err = "native head: meta.head_i8 does not describe an int8 head of the canonical dimensions";
        return false;
    }
    n_in_ = (int) n_in;
    n_out_ = (int) n_out;
    bytes_ = basalt::kernels::w8a8_plane_bytes(n_out_, n_in_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes_) != cudaSuccess ||
        cudaMalloc(&scratch_, basalt::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        cudaGetLastError();
        err = "native head: no room for the int8 head";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int file = reads.file(r);
    const uint64_t codes = (uint64_t) n_in_ * (uint64_t) n_out_;
    LoadItem c;
    c.file = file;
    c.off = r.offset;
    c.bytes = codes;
    c.dev = p;
    c.device = dev;
    reads.add(c);
    LoadItem sc = c;
    sc.off = r.offset + so->u64();
    sc.bytes = (uint64_t) n_out_ * 4;
    sc.dev = static_cast<uint8_t*>(p) + ((codes + 15) & ~15ull);
    reads.add(sc);
    i8p_ = p;
    return true;
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    if (i8p_ != nullptr) {   // the int8 rows as bit planes, in place: every kernel of this head reads them
        basalt::kernels::i8p_pack(i8p_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the int8 head's bit planes failed";
            return false;
        }
    }
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (planes_planned()) {
        basalt::kernels::q80p_pack(weights_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        basalt::kernels::q6k_vproxy_pack(weights_, n_in_, n_out_, vproxy_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(vproxy_);
            vproxy_ = nullptr;
        }
        cudaGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (i8p_ != nullptr) {   // W8A8 on the int8 head's planes (the activations rounded once, from the floats)
            basalt::kernels::w8a8_quantize(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::i8p_head(i8p_, n_in_, n_out_, scratch_, 1, logits, stream);
        } else if (type_ == 13) {
            basalt::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (planes_) {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::run_topk(const float* mixed_f32, const uint16_t* mixed_bf16, int64_t n_rows, int topk,
                          int32_t* out_ids, uint16_t* out_logits_f16, void* stream, std::string& err,
                          void* scratch_region, size_t scratch_bytes, bool exact_w8a8) const {
    if (n_rows <= 0) return true;
    if (!loaded() || (!mixed_f32 && !mixed_bf16) || !out_ids || !out_logits_f16 || !stream) {
        err = "native head topk: requires loaded weights, device inputs, host outputs, and stream";
        return false;
    }
    if (topk < 1 || topk > basalt::kernels::kLogprobMaxTop) {
        err = "native head topk: topk out of range (1..64)";
        return false;
    }
    const auto align256 = [](size_t b) -> size_t { return (b + 255u) & ~(size_t) 255u; };
    const auto cs = static_cast<cudaStream_t>(stream);
    const bool use_head_topk = !exact_w8a8 && i8p_ != nullptr && n_in_ == basalt::kernels::head_topk::kHidden &&
                               topk <= basalt::kernels::head_topk::kTop;
    if (!use_head_topk && mixed_f32 == nullptr) {
        err = "native head topk: exact head path requires FP32 mixed rows";
        return false;
    }

    struct OwnedBuf {
        void* ptr = nullptr;
        ~OwnedBuf() {
            if (ptr != nullptr) (void) cudaFree(ptr);
        }
    } owned;

    auto bytes_for = [&](int B) -> size_t {
        const size_t lp_b = align256((size_t) B * (size_t) basalt::kernels::kLogprobStride * sizeof(float));
        if (use_head_topk) {
            const size_t scr_b = align256(basalt::kernels::head_topk::scratch_bytes(n_out_, B));
            const size_t pack_b = mixed_bf16 == nullptr ? align256((size_t) B * (size_t) n_in_ * sizeof(uint16_t)) : 0u;
            return scr_b + lp_b + pack_b;
        }
        const size_t logits_b = align256((size_t) B * (size_t) n_out_ * sizeof(float));
        const size_t lps_b = align256(basalt::kernels::row_logprobs_scratch_floats(B, n_out_) * sizeof(float));
        const size_t picks_b = align256((size_t) B * sizeof(int32_t));
        const size_t xq_b = i8p_ == nullptr ? align256(basalt::kernels::native_q8_1_bytes(n_in_, B)) : 0u;
        return logits_b + lps_b + lp_b + picks_b + xq_b;
    };

    // Pick a VRAM-safe chunk size B; prefer reusing the caller's idle scratch region (zero extra allocations).
    const int head_topk_cands[] = {128, 64, 32, 16, 8};
    const int i8_exact_cands[] = {32, 16, 8, 4, 1};
    const int mmvq_cands[] = {8, 4, 2, 1};
    const int* cands = use_head_topk ? head_topk_cands : (i8p_ != nullptr ? i8_exact_cands : mmvq_cands);
    const int n_cands = use_head_topk ? 5 : (i8p_ != nullptr ? 5 : 4);

    int chunk_B = 0;
    uint8_t* base = nullptr;
    if (scratch_region != nullptr && scratch_bytes > 0) {
        for (int i = 0; i < n_cands; ++i) {
            const int B = (int) std::min<int64_t>(n_rows, cands[i]);
            if (B > 0 && bytes_for(B) <= scratch_bytes) {
                chunk_B = B;
                base = static_cast<uint8_t*>(scratch_region);
                break;
            }
        }
    }
    if (base == nullptr) {
        // Bound temporary allocation to <= ~36 MiB on 16 GB cards (B <= 64 for head_topk, B <= 32 for exact).
        const int max_alloc_B = use_head_topk ? 64 : (i8p_ != nullptr ? 32 : 8);
        for (int i = 0; i < n_cands; ++i) {
            if (cands[i] > max_alloc_B) continue;
            const int B = (int) std::min<int64_t>(n_rows, cands[i]);
            if (B <= 0) continue;
            const size_t need = bytes_for(B);
            if (cudaMalloc(&owned.ptr, need) == cudaSuccess) {
                chunk_B = B;
                base = static_cast<uint8_t*>(owned.ptr);
                break;
            }
            (void) cudaGetLastError();
        }
        if (base == nullptr) {
            err = "native head topk: out of device memory for chunked top-K scratch";
            return false;
        }
    }

    uint8_t* cur = base;
    auto take = [&](size_t bytes) -> void* {
        void* p = cur;
        cur += align256(bytes);
        return p;
    };

    void* topk_scr = nullptr;
    float* logits = nullptr;
    float* lp_scr = nullptr;
    float* lp_dev = nullptr;
    int32_t* picks_dev = nullptr;
    void* xq_dev = nullptr;
    uint16_t* bf16_dev = nullptr;

    const int kStride = basalt::kernels::kLogprobStride;
    if (use_head_topk) {
        topk_scr = take(basalt::kernels::head_topk::scratch_bytes(n_out_, chunk_B));
        lp_dev = static_cast<float*>(take((size_t) chunk_B * (size_t) kStride * sizeof(float)));
        if (mixed_bf16 == nullptr) bf16_dev = static_cast<uint16_t*>(take((size_t) chunk_B * (size_t) n_in_ * sizeof(uint16_t)));
    } else {
        logits = static_cast<float*>(take((size_t) chunk_B * (size_t) n_out_ * sizeof(float)));
        lp_scr = static_cast<float*>(take(basalt::kernels::row_logprobs_scratch_floats(chunk_B, n_out_) * sizeof(float)));
        lp_dev = static_cast<float*>(take((size_t) chunk_B * (size_t) kStride * sizeof(float)));
        picks_dev = static_cast<int32_t*>(take((size_t) chunk_B * sizeof(int32_t)));
        if (i8p_ == nullptr) xq_dev = take(basalt::kernels::native_q8_1_bytes(n_in_, chunk_B));
        if (cudaMemsetAsync(picks_dev, 0, (size_t) chunk_B * sizeof(int32_t), cs) != cudaSuccess) {
            err = std::string("native head topk: picks memset failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }

    const uint8_t* i8_planes = static_cast<const uint8_t*>(i8p_);
    const float* i8_scales = i8p_ != nullptr
        ? reinterpret_cast<const float*>(i8_planes + (((size_t) n_out_ * (size_t) n_in_ + 15u) & ~(size_t) 15u))
        : nullptr;

    std::vector<float> h_lp((size_t) chunk_B * (size_t) kStride);

    try {
        for (int64_t off = 0; off < n_rows; off += chunk_B) {
            const int nb = (int) std::min<int64_t>(chunk_B, n_rows - off);
            if (use_head_topk) {
                const uint16_t* x_bf16 = mixed_bf16 != nullptr ? (mixed_bf16 + (size_t) off * (size_t) n_in_) : bf16_dev;
                if (mixed_bf16 == nullptr) {
                    basalt::kernels::wgemm::pack(mixed_f32 + (size_t) off * (size_t) n_in_, n_in_, n_in_, nb, bf16_dev, stream);
                }
                basalt::kernels::head_topk::run(x_bf16, nb, 1, 1, i8_planes, i8_scales, nullptr, n_out_, lp_dev, kStride,
                                                topk_scr, stream);
            } else {
                const float* x_f32 = mixed_f32 + (size_t) off * (size_t) n_in_;
                if (i8p_ != nullptr) {
                    basalt::kernels::w8a8_quantize(x_f32, scratch_, n_in_, nb, stream);
                    if (basalt::kernels::w8a8_vhead_full_supported(n_in_, n_out_, nb)) {
                        basalt::kernels::w8a8_vhead_full(i8p_, n_in_, n_out_, scratch_, nb, logits, stream);
                    } else {
                        basalt::kernels::i8p_head(i8p_, n_in_, n_out_, scratch_, nb, logits, stream);
                    }
                } else if (type_ == 13) {
                    basalt::kernels::native_q5_k_f32(weights_, x_f32, xq_dev, logits, n_in_, n_out_, nb, stream);
                } else if (planes_) {
                    basalt::kernels::native_quantize_q8_1(x_f32, xq_dev, n_in_, nb, stream);
                    basalt::kernels::q80p_mmvq(weights_, xq_dev, logits, n_in_, n_out_, nb, stream);
                } else {
                    basalt::kernels::native_quantize_q8_1(x_f32, xq_dev, n_in_, nb, stream);
                    basalt::kernels::native_mmvq(type_, weights_, xq_dev, logits, n_in_, n_out_, nb, stream);
                }
                basalt::kernels::row_logprobs(logits, nb, n_out_, picks_dev, topk, lp_dev, lp_scr, stream);
            }

            if (cudaMemcpyAsync(h_lp.data(), lp_dev, (size_t) nb * (size_t) kStride * sizeof(float), cudaMemcpyDeviceToHost,
                                cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                err = std::string("native head topk: D2H sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }

            for (int r = 0; r < nb; ++r) {
                const float* row = h_lp.data() + (size_t) r * (size_t) kStride;
                const float lse = row[1];   // 0.0f for head_topk; exact logsumexp for row_logprobs
                int32_t* dst_id = out_ids + (size_t) (off + r) * (size_t) topk;
                uint16_t* dst_lg = out_logits_f16 + (size_t) (off + r) * (size_t) topk;
                for (int j = 0; j < topk; ++j) {
                    int32_t id = -1;
                    std::memcpy(&id, &row[2 + 2 * j], sizeof(int32_t));
                    const float raw_logit = row[3 + 2 * j] + lse;
                    dst_id[j] = id;
                    dst_lg[j] = basalt::kernels::f16_from_f32(raw_logit);
                }
            }
        }
    } catch (const std::exception& error) {
        (void) cudaStreamSynchronize(cs);
        err = std::string("native head topk: ") + error.what();
        return false;
    }

    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head topk: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (hot_) cudaFree(hot_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err) {
    try {
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const basalt::TensorInfo* t = model.find("token_embd.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !basalt::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = basalt::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || basalt::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        LoadItem it;   // the table, read in the caller's pass
        it.file = reads.file(gguf.path(), gguf.file());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes_;
        if (cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess) {
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            it.dev = d;
            cudaGetDevice(&it.device);
            reads.add(it);
            basalt::log::warn("basalt", "native embedding: cannot pin %llu MiB, kept in VRAM instead",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            it.host = (uint8_t*) host_;
            reads.add(it);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
            // the hot rows: without the VRAM for them every row stays on the mapped path
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
                n_hot_ = n_hot;
                cudaGetDevice(&hot_device_);
                LoadItem hot;   // copied from the table once it has landed
                hot.from = (const uint8_t*) host_;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                hot.count = 0;
                reads.add(hot);
            } else {
                if (hot_) cudaFree(hot_);
                hot_ = nullptr;
                cudaGetLastError();
            }
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const bool hot = dev == hot_device_;
    basalt::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    basalt::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace basalt::core

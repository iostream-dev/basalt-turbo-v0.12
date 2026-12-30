// src/models/qwen4exp/decode/dflash2.cpp - the DFlash2 drafter's runtime: bind, commit, draft and take.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

bool draft_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("dflash2: draft: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace

void Dflash2Drafter::destroy_batch_graphs() {
    for (auto& g : graph_cache_.batches)
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
    graph_cache_.batches.clear();
    batch_warmed_ = false;
    solo_graph_warned_ = false;
    for (cudaGraphExec_t g : parts_)
        if (g) cudaGraphExecDestroy(g);
    parts_.clear();
}

Dflash2Drafter::~Dflash2Drafter() {
    flush_dumps();
    destroy_batch_graphs();
    reset_extended();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_draws_) cudaFreeHost(h_draws_);
    if (lane1_taps_host_) cudaFreeHost(lane1_taps_host_);
    if (pred_host_) cudaFreeHost(pred_host_);
    if (succ_host_) cudaFreeHost(succ_host_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
    if (lane0_ev_) cudaEventDestroy(lane0_ev_);
    if (solo_ids_host_) cudaFreeHost(solo_ids_host_);
    for (int b = 0; b < kOutBanks; ++b) {
        if (ids_host_[b]) cudaFreeHost(ids_host_[b]);
        if (q_ids_host_[b]) cudaFreeHost(q_ids_host_[b]);
        if (q_p_host_[b]) cudaFreeHost(q_p_host_[b]);
    }
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

uint64_t Dflash2Drafter::bind_bytes(const Dflash2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    if (head.i8 && n_embd == kernels::head_topk::kHidden && c.top_k <= kernels::head_topk::kTop) {
        const int max_cols = c.block * std::min(std::max(sessions, 1), kBatchSlots);
        std::vector<int32_t> base;
        std::string err;
        if (dflash2_head_mode(vocab.empty() ? 0 : vocab.size()) == Dflash2Head::Listed &&
            dflash2_read_list(vocab, n_vocab, c.top_k, base, err)) {
            const int64_t rows = dflash2_listed_rows((int64_t) base.size());
            const auto extra = dflash2_extended(vocab, n_vocab, base);
            const int64_t wide = extra.empty() ? 0 : dflash2_listed_rows((int64_t) extra.size());
            const int64_t peak = std::max(rows, wide);
            const uint64_t scr = std::max(kernels::head_topk::scratch_bytes(peak, max_cols),
                                          kernels::head_topk::screen_scratch_bytes(peak, max_cols));
            const uint64_t screens = kernels::head_topk::screen_bytes(rows) +
                                     (wide > 0 ? kernels::head_topk::screen_bytes(wide) : 0);
            return scr + screens + (uint64_t) (rows + wide) * 4;
        }
        return kernels::head_topk::scratch_bytes(n_vocab, max_cols);
    }
    return (uint64_t) c.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c.block, (int) n_vocab) * 4;
}

void Dflash2Drafter::reset_extended() {
    if (ext_stage_pending_ && ext_stage_done_ != nullptr) (void) cudaEventSynchronize(ext_stage_done_);
    ext_stage_pending_ = false;
    if (ext_stage_done_ != nullptr) { cudaEventDestroy(ext_stage_done_); ext_stage_done_ = nullptr; }
    if (ext_stage_ != nullptr) { cudaFreeHost(ext_stage_); ext_stage_ = nullptr; }
    if (extended_screen_ != nullptr) { cudaFree(extended_screen_); extended_screen_ = nullptr; }
    if (extended_map_ != nullptr) { cudaFree(extended_map_); extended_map_ = nullptr; }
    extended_base_ = 0;
    extended_rows_ = 0;
    added_.clear();
}

bool Dflash2Drafter::init_extended(int64_t n_vocab, const std::vector<int32_t>& base, const std::vector<int32_t>& extra,
                                   std::string& err) {
    reset_extended();
    extended_base_ = (int64_t) extra.size();
    extended_rows_ = dflash2_listed_rows(extended_base_);
    bool ok = cudaMalloc(&extended_map_, (size_t) extended_rows_ * 4) == cudaSuccess;
    if (ok && cudaHostAlloc((void**) &ext_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
        ext_stage_ = nullptr;
        ok = false;
    }
    if (ok && cudaEventCreateWithFlags(&ext_stage_done_, cudaEventDisableTiming) != cudaSuccess) {
        ext_stage_done_ = nullptr;
        ok = false;
    }
    if (!ok) {
        (void) cudaGetLastError();
        reset_extended();
        err = "dflash2: out of device memory for the extended draft vocabulary";
        return false;
    }
    if (cudaMemcpy(extended_map_, extra.data(), extra.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(extended_map_ + extended_base_, 0xff, (size_t) (extended_rows_ - extended_base_) * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        reset_extended();
        err = "dflash2: the extended draft vocabulary upload failed";
        return false;
    }
    added_.assign((size_t) n_vocab, 0);
    for (int32_t t : extra) added_[(size_t) t] = 1;
    for (int32_t t : base) added_[(size_t) t] = 0;
    {
        const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
        ext_ctx_.reset(n_vocab, extra.data(), extended_base_);
    }
    if (i8_planes_ != nullptr && i8_scales_ != nullptr) {
        const size_t sb = kernels::head_topk::screen_bytes(extended_rows_);
        if (cudaMalloc(&extended_screen_, sb) == cudaSuccess) {
            bool pack_ok = cudaMemset(extended_screen_, 0, sb) == cudaSuccess;
            if (pack_ok) {
                kernels::head_topk::screen_pack(i8_planes_, i8_scales_, extended_map_, 0, extended_base_,
                                                extended_screen_, extended_rows_, nullptr);
                pack_ok = cudaDeviceSynchronize() == cudaSuccess;
            }
            if (!pack_ok) {
                (void) cudaGetLastError();
                cudaFree(extended_screen_);
                extended_screen_ = nullptr;
            }
        } else {
            (void) cudaGetLastError();
            extended_screen_ = nullptr;
        }
    }
    basalt::log::info("basalt dflash2", "extended draft head over %lld tokens%s", (long long) extended_base_,
                      extended_screen_ != nullptr ? " (2-bit screen)" : "");
    return true;
}

bool Dflash2Drafter::send_extended(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (extended_map_ == nullptr) return true;
    if (ext_stage_pending_) {
        if (cudaEventSynchronize(ext_stage_done_) != cudaSuccess) {
            err = "dflash2: the extended context rows' upload failed";
            return false;
        }
        ext_stage_pending_ = false;
        const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
        ext_ctx_.released();
    }
    Dflash2CtxRows::Upload u;
    {
        const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
        for (int i = 0; i < n; ++i) ext_ctx_.note(anchors[i]);
        u = ext_ctx_.stage(ext_stage_);
        if (u.spans == 0 && ext_ctx_.busy()) {
            err = "dflash2: the extended context rows' staging is lost";
            return false;
        }
    }
    if (u.spans == 0) return true;
    bool ok = true;
    for (int k = 0; k < u.spans; ++k) {
        ok = ok && cudaMemcpyAsync(extended_map_ + extended_base_ + u.first[k], ext_stage_ + u.first[k], (size_t) u.n[k] * 4,
                                   cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (ok && extended_screen_ != nullptr)
            kernels::head_topk::screen_pack(i8_planes_, i8_scales_, extended_map_, extended_base_ + u.first[k], u.n[k],
                                            extended_screen_, extended_rows_, s);
    }
    if (!ok || cudaEventRecord(ext_stage_done_, s) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(s) == cudaSuccess) {
            const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
            ext_ctx_.released();
        }
        err = "dflash2: the extended context rows' upload failed";
        return false;
    }
    ext_stage_pending_ = true;
    const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
    ext_ctx_.sent(u);
    return true;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    destroy_batch_graphs();
    reset_extended();
    coverage_.assign(rings_.size(), {});
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dflash2", err, i8_planes_, i8_scales_)) return false;
        int64_t scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        if (vocab_map_.on()) {
            std::vector<int32_t> base;
            std::string dummy_err;
            if (dflash2_read_list(vocab_, n_vocab, c_.top_k, base, dummy_err)) {
                const auto extra = dflash2_extended(vocab_, n_vocab, base);
                if (!extra.empty()) {
                    if (!init_extended(n_vocab, base, extra, err)) return false;
                    scored = std::max(scored, extended_rows_);
                }
            }
        }
        const bool screened = vocab_map_.screen() != nullptr || extended_screen_ != nullptr;
        const size_t scr = screened ? std::max(kernels::head_topk::scratch_bytes(scored, rows_max_),
                                               kernels::head_topk::screen_scratch_bytes(scored, rows_max_))
                                    : kernels::head_topk::scratch_bytes(scored, rows_max_);
        topk_scr_ = dev(scr, ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    // the other heads score the whole vocabulary: a list given on its own (--draft-vocab) is refused, not ignored
    if (vocab_.held) { err = "dflash2: --draft-vocab: this head scores the whole vocabulary"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    vocab_map_.note_prompt(ids, n);
    if (extended_map_ == nullptr || ids == nullptr) return;
    const std::lock_guard<std::mutex> lock(ext_ctx_mu_);
    ext_ctx_.note_prompt(ids, n);
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(ln, T): the layers whose rows fit the lane's buffers together, at most kTapRows rows.
int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes(const Dflash2Config& c) {
    return (uint64_t) c.layers * 2 * (uint64_t) ring_cells(c) * (uint64_t) c.n_kv * (uint64_t) c.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
    }
    if (!parity_dir_.empty()) {
        std::lock_guard<std::mutex> pguard(parity_mu_);
        if (sess >= 0 && (size_t) sess < parity_shadow_.size() && parity_shadow_[(size_t) sess].ready())
            parity_shadow_[(size_t) sess].forget_before(std::max<int64_t>(pos, 0));
    }
}

const char* Dflash2Drafter::fmt_name(wg::Format fmt) {
    switch (fmt) {
        case wg::Format::Bf16: return "BF16";
        case wg::Format::Q8: return "Q8_0";
        case wg::Format::Nvfp4: return "NVFP4_PLANES";
        case wg::Format::F8: return "FP8";
        case wg::Format::Mxfp8: return "MXFP8";
    }
    return "UNKNOWN";
}

void Dflash2Drafter::arm_dumps(bool on) {
    dumps_armed_ = on;
    if (on && !parity_dir_.empty() && parity_max_steps_ > 0) {
        std::lock_guard<std::mutex> pguard(parity_mu_);
        if (parity_shadow_.size() < rings_.size()) parity_shadow_.resize(rings_.size());
    }
}

bool Dflash2Drafter::tap_dump_end_sequence(std::string& err) {
    if (!tap_writer_.is_open()) return true;
    return tap_writer_.end_sequence(err);
}

void Dflash2Drafter::flush_dumps() {
    if (tap_writer_.is_open()) {
        std::string err;
        if (!tap_writer_.flush(err)) basalt::log::warn("basalt dflash2", "tap_dump flush failed: %s", err.c_str());
        basalt::log::info("basalt dflash2", "tap_dump closed: %lld tokens across %lld sequences (%d shards)",
                          (long long) tap_writer_.total_tokens(), (long long) tap_writer_.total_sequences(),
                          tap_writer_.shard_index() + 1);
        tap_writer_.close();
    }
}

bool Dflash2Drafter::dump_prefill_chunk(int sess, int row0, int n, int64_t pos, const uint16_t* taps_override,
                                        const Dflash2TapDumpCtx& ctx, std::string& err) {
    if (ctx.tokens == nullptr || ctx.head == nullptr ||
        (ctx.final_mixed_f32 == nullptr && ctx.final_mixed_bf16 == nullptr)) {
        err = "dflash2: tap_dump requires tokens, target head, and final post-output-HC hidden states";
        return false;
    }
    const int64_t K = tap_ld();
    if (!tap_writer_.is_open()) {
        Dflash2TapShardConfig cfg;
        cfg.root_dir = tap_dump_dir_;
        cfg.topk = tap_dump_topk_;
        cfg.shard_target_tokens = tap_dump_shard_tokens_;
        cfg.n_targets = (int) c_.targets.size();
        cfg.hidden_size = n_embd_;
        cfg.vocab_size = n_vocab_ > 0 ? n_vocab_ : ctx.head->n_out();
        cfg.target_layers = c_.targets;
        cfg.hc_mean = c_.hc_mean;
        cfg.mask_token_id = c_.mask_id;
        const bool use_htk = !tap_dump_exact_head_ && ctx.head->i8p() != nullptr &&
                             ctx.head->n_in() == kernels::head_topk::kHidden &&
                             tap_dump_topk_ <= kernels::head_topk::kTop;
        cfg.head_mode = use_htk ? "head_topk_bf16" : (ctx.head->i8p() != nullptr ? "w8a8_exact" : "native_mmvq_exact");
        if (!tap_writer_.init(cfg, err)) return false;
    }

    const size_t n_elems = (size_t) n * (size_t) K;
    tap_stage_f32_.resize(n_elems);
    if (taps_override == nullptr && lane1_taps_host_ != nullptr) {
        // Prefill's stream is already synchronized before on_chunk, so mapped host BF16 taps are ready with zero D2H copy.
        const uint16_t* src_bf16 = static_cast<const uint16_t*>(lane1_taps_host_) + (size_t) row0 * (size_t) K;
        for (size_t i = 0; i < n_elems; ++i) tap_stage_f32_[i] = kernels::f32_from_bf16(src_bf16[i]);
    } else {
        const uint16_t* d_src = taps_override != nullptr ? taps_override : lane_[1].taps;
        std::vector<uint16_t> stage_bf16(n_elems);
        if (cudaMemcpyAsync(stage_bf16.data(), d_src + (size_t) row0 * (size_t) K,
                            n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, own_) != cudaSuccess ||
            cudaStreamSynchronize(own_) != cudaSuccess) {
            err = std::string("dflash2: tap_dump D2H taps copy failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (size_t i = 0; i < n_elems; ++i) tap_stage_f32_[i] = kernels::f32_from_bf16(stage_bf16[i]);
    }
    const float* h_taps = tap_stage_f32_.data();

    tap_topk_ids_.resize((size_t) n * (size_t) tap_dump_topk_);
    tap_topk_logits_.resize((size_t) n * (size_t) tap_dump_topk_);
    {
        const OnDevice od(ctx.head_device);
        void* run_stream = ctx.head_stream != nullptr ? ctx.head_stream : static_cast<void*>(own_);
        if (!ctx.head->run_topk(ctx.final_mixed_f32, ctx.final_mixed_bf16, n, tap_dump_topk_, tap_topk_ids_.data(),
                                tap_topk_logits_.data(), run_stream, err, ctx.head_scratch, ctx.head_scratch_bytes,
                                tap_dump_exact_head_)) {
            return false;
        }
    }
    return tap_writer_.append(ctx.tokens, h_taps, tap_topk_ids_.data(), tap_topk_logits_.data(), n, pos, sess,
                              ctx.seq_start, err);
}

bool Dflash2Drafter::shadow_parity_commit(int sess, int64_t pos, int n, const uint16_t* dev_taps,
                                          const uint16_t* dev_ctx_bf16, cudaStream_t s, std::string& err) {
    const int64_t K = tap_ld(), N = n_embd_;
    std::vector<uint16_t> h_taps_bf16((size_t) n * (size_t) K);
    std::vector<uint16_t> h_ctx((size_t) n * (size_t) N);
    if (cudaMemcpyAsync(h_taps_bf16.data(), dev_taps, h_taps_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(h_ctx.data(), dev_ctx_bf16, h_ctx.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("dflash2: parity commit shadow copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::vector<float> h_taps(h_taps_bf16.size());
    for (size_t i = 0; i < h_taps_bf16.size(); ++i) h_taps[i] = kernels::f32_from_bf16(h_taps_bf16[i]);
    std::lock_guard<std::mutex> pguard(parity_mu_);
    if (parity_shadow_.size() < rings_.size()) parity_shadow_.resize(rings_.size());
    auto& sh = parity_shadow_[(size_t) sess];
    if (!sh.ready()) sh.init(cap_, K, N);
    sh.record(pos, n, h_taps.data(), h_ctx.data());
    return true;
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    int64_t floor = 0;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        if (sess >= 0 && (size_t) sess < from_.size()) {
            from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
            floor = from_[(size_t) sess];
        }
    }
    if (floor > 0 && !parity_dir_.empty()) {
        std::lock_guard<std::mutex> pguard(parity_mu_);
        if (sess >= 0 && (size_t) sess < parity_shadow_.size() && parity_shadow_[(size_t) sess].ready())
            parity_shadow_[(size_t) sess].forget_before(floor);
    }
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

// rows [row0, row0 + n) of `taps` (null: the lane's) where the fc's product reads them: in place on the device, mapped host rows
// through one copy into the lane's activations (the product's tiles would each cross the bus for them)
bool Dflash2Drafter::device_taps(Lane& ln, const uint16_t* taps, int row0, int n, cudaStream_t s, const uint16_t*& rows,
                                 std::string& err) {
    const size_t at = (size_t) row0 * (size_t) tap_ld();
    rows = (taps != nullptr ? taps : ln.taps) + at;
    if (taps == nullptr && (&ln != &lane_[1] || lane1_taps_host_ == nullptr)) return true;
    const cudaError_t e = cudaMemcpyAsync(ln.act, rows, (size_t) n * (size_t) tap_ld() * sizeof(uint16_t), cudaMemcpyDefault, s);
    if (e != cudaSuccess) {
        err = std::string("dflash2: a commit's taps: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    rows = static_cast<const uint16_t*>(ln.act);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                            const uint16_t* taps_override, const Dflash2TapDumpCtx* dump_ctx) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    if (lane == 1 && dump_ctx != nullptr && tap_dump_active()) {
        if (!dump_prefill_chunk(sess, row0, n, pos, taps_override, *dump_ctx, err)) return false;
    }
    if (lane == 1 && lane_[1].scratch_rows > 0 && n > lane_[1].scratch_rows) {
        const int step = lane_[1].scratch_rows;
        for (int off = 0; off < n; off += step) {
            const int cnt = std::min(step, n - off);
            if (!commit(1, sess, row0 + off, cnt, pos + off, s, err, taps_override, nullptr)) return false;
        }
        return true;
    }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    const int srows = ln.scratch_rows > 0 ? ln.scratch_rows : ln.rows;
    if (ln.at + n > (int64_t) kStages * srows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    if (const cudaError_t e = cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s); e != cudaSuccess) {
        err = std::string("dflash2: commit: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    const uint16_t* rows = nullptr;
    if (!device_taps(ln, taps_override, row0, n, s, rows, err)) return false;
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, rows, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    if (s != early_ && parity_dump_pending()) {
        const uint16_t* src_taps = taps_override != nullptr ? taps_override : ln.taps;
        if (!shadow_parity_commit(sess, pos, n, src_taps + (size_t) row0 * K, static_cast<const uint16_t*>(ln.act), s, err))
            return false;
    }
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err, const uint16_t* taps_override) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    if (count > kernels::kWindowSegsMax || row0[0] != 0) {
        err = "dflash2: a commit's windows do not start at row 0 or exceed the segments of a launch";
        return false;
    }
    for (int i = 0; i + 1 < count; ++i)
        if (row0[i + 1] <= row0[i]) {
            err = "dflash2: a commit's windows are not in row order";
            return false;
        }
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * ln.rows) {
        if (lane0_ev_recorded_ && lane0_ev_ != nullptr) {
            const cudaError_t q = cudaEventQuery(lane0_ev_);
            if (q == cudaErrorNotReady) {
                if (cudaEventSynchronize(lane0_ev_) != cudaSuccess) {
                    err = "dflash2: waiting on prior lane-0 work failed";
                    return false;
                }
            } else if (q != cudaSuccess) {
                err = "dflash2: querying prior lane-0 event failed";
                return false;
            }
        }
        ln.at = 0;
    }
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
        err = "dflash2: waiting on lane-0 event failed";
        return false;
    }
    if (const cudaError_t e = cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s); e != cudaSuccess) {
        err = std::string("dflash2: commit_window: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    const uint16_t* rows = nullptr;
    if (!device_taps(ln, taps_override, 0, T, s, rows, err)) return false;
    const kernels::PdlScope pdl(true, true);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, rows, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    if (parity_dump_pending()) {
        const uint16_t* src_taps = taps_override != nullptr ? taps_override : ln.taps;
        std::vector<uint16_t> h_taps_bf16((size_t) T * (size_t) K);
        std::vector<uint16_t> h_ctx((size_t) T * (size_t) N);
        if (cudaMemcpyAsync(h_taps_bf16.data(), src_taps, h_taps_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(h_ctx.data(), ln.act, h_ctx.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            err = std::string("dflash2: parity commit_window copy failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        std::vector<float> h_taps(h_taps_bf16.size());
        for (size_t i = 0; i < h_taps_bf16.size(); ++i) h_taps[i] = kernels::f32_from_bf16(h_taps_bf16[i]);
        std::lock_guard<std::mutex> pguard(parity_mu_);
        if (parity_shadow_.size() < rings_.size()) parity_shadow_.resize(rings_.size());
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            auto& sh = parity_shadow_[(size_t) sess[i]];
            if (!sh.ready()) sh.init(cap_, K, N);
            sh.record(pos[i], n[i], h_taps.data() + (size_t) row0[i] * (size_t) K,
                      h_ctx.data() + (size_t) row0[i] * (size_t) N);
        }
    }
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        // every slot's rows in one launch: a segment runs from its first row to the next one's, so a window's rejected rows
        // land in cells past the kept ones, which the next block writes before anything reads them (cap_ holds a window's rows over)
        kernels::PrepSegs ps;
        ps.n = count;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.row0[i] = row0[i];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell_host[i] = pos[i];
        }
        ps.row0[count] = T;
        kernels::attn_qk_prepare_segs(nullptr, kb, vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, 0, c_.n_kv, nullptr, ps, s,
                                      c_.head_dim, false, cap_);
    }
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return false;
        }
        lane0_ev_recorded_ = true;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::retire_scratch(std::string& err) {
    if (!scratch_in_flight_) return true;
    scratch_in_flight_ = false;
    batch_failed_ = !draft_ok(cudaStreamSynchronize(scratch_stream_), err);
    return !batch_failed_;
}

void Dflash2Drafter::pre_attn(int l, cudaStream_t s, bool normed) {
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    const Layer& D = L_[(size_t) l];
    if (!normed) wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
    {
        const Mat* w[1] = {&D.conv_a};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, B, N, c_.conv_group, s, &segs);
    const Mat* w[3] = {&D.q, &D.k, &D.v};
    const int64_t r[3] = {AQ, KV, KV};
    float* y[3] = {q_, kb_, vb_};
    gemm(w, r, y, 3, N, act_, B, lane_[0].ws, s);
}

void Dflash2Drafter::post_attn(int l, cudaStream_t s) {
    const bool last = l + 1 == c_.layers;
    const int B = c_.block;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    const Layer& D = L_[(size_t) l];
    {
        const Mat* w[1] = {&D.o};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm(w, r, y, 1, AQ, act_, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
    }
    // the convolution into the residual and the MLP's norm of it in one launch
    kernels::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, D.post_norm, c_.eps, act_, xn_,
                                     B, N, c_.conv_group, 0, s, &segs);
    {
        const Mat* w[1] = {&D.conv_f};
        const int64_t r[1] = {4LL * groups};
        float* y[1] = {dyn_};
        gemm(w, r, y, 1, N, act_, B, lane_[0].ws, s);
    }
    kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, B, N, c_.conv_group, s, &segs);
    const bool fuse_sw = df2_swiglu_fuse_on_ && D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4;
    const void* down_act = act_;
    if (fuse_sw) {
        wg::Call cl;
        cl.fmt = wg::Format::Nvfp4;
        cl.K = N;
        cl.n = 2;
        cl.epi = wg::Epilogue::SwiGLU;
        cl.act_out = g_;
        cl.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
        cl.m[1] = {D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
        wg::gemm(cl, act_, B, lane_[0].ws, s);
        down_act = g_;
    } else {
        const Mat* w[2] = {&D.gate, &D.up};
        const int64_t r[2] = {c_.ff, c_.ff};
        float* y[2] = {g_, u_};
        gemm(w, r, y, 2, N, act_, B, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
        kernels::swiglu_bf16(g_, u_, act_, B, c_.ff, c_.ff, s);
    }
    {
        const Mat* w[1] = {&D.down};
        const int64_t r[1] = {N};
        float* y[1] = {tmp_};
        gemm(w, r, y, 1, c_.ff, down_act, B, lane_[0].ws, s, kernels::q8mma::Table::Projection);
    }
    // likewise with the norm of what reads the residual next: the next layer's attention, or the head's (rows 1 .. B - 1)
    kernels::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_,
                                     last ? norm_ : L_[(size_t) l + 1].attn_norm, c_.eps, act_, xn_, B, N, c_.conv_group,
                                     last ? 1 : 0, s, &segs);
}

bool Dflash2Drafter::send_vocab(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    Dflash2CtxRows::Upload u;
    if (!vocab_map_.send(anchors, n, s, "dflash2", err, &u)) return false;
    if (ctx_ids_ != nullptr) {
        for (int k = 0; k < u.spans; ++k)
            kernels::stage_selector(vocab_map_.map() + vocab_map_.base_rows(), ctx_ids_, col_of_, listed_rows_,
                                    (int) u.first[k], (int) u.n[k], c_.rank, pred_all_, succ_all_, pred_, succ_, s);
    }
    return true;
}

// rows 1 .. B - 1, normed by the last layer's post_attn: the head's candidates, the selector's projection, one path through them
void Dflash2Drafter::head_pick(cudaStream_t s, const kernels::CandidateDraw* draw_in, bool extended) {
    const int D1 = c_.block - 1;
    const int64_t N = n_embd_;
    if (topk_scr_ != nullptr) {
        const bool use_ext = extended && extended_map_ != nullptr;
        const int32_t* map = use_ext ? extended_map_ : vocab_map_.map();
        const void* scr = use_ext ? extended_screen_ : vocab_map_.screen();
        const int64_t rows = use_ext ? extended_rows_ : (vocab_map_.on() ? vocab_map_.rows() : n_vocab_);
        if (scr != nullptr)
            kernels::head_topk::run_screened(static_cast<const uint16_t*>(act_), D1, D1, D1, scr, i8_planes_, i8_scales_,
                                             map, rows, lp_, kernels::kLogprobStride, topk_scr_, s);
        else
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, map, rows, lp_,
                                    kernels::kLogprobStride, topk_scr_, s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::CandidateDraw draw;
    if (draw_in != nullptr && draw_in->temperature > 0.0f) {
        draw = *draw_in;
        bind_draw_bank(draw, nullptr, 0, D1, c_.top_k, q_ids_, q_p_);
    }
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, solo_ids_, conf_, draw, s,
                            nullptr, pair_weight_, pairs_, {col_of_, pred_all_, succ_all_});
}

// Part k of a draft between two attention calls: the anchor's embedding and layer 0 up to its attention (k = 0), else
// layer k - 1 past its attention and then layer k up to its attention, or the head after the last layer.
void Dflash2Drafter::part(int k, cudaStream_t s, const kernels::CandidateDraw* draw_in, bool extended) {
    kernels::PdlScope pdl(true, true);   // each kernel may start while the one before it finishes; the first follows a graph
    if (k == 0) native_embed()->gather_dev(tok_, 1, x_, s);   // rows 1 .. B - 1: the mask rows, copied in by draft
    else post_attn(k - 1, s);
    if (k < c_.layers) pre_attn(k, s, k > 0);
    else head_pick(s, draw_in, extended);
}

// Runs part k as a graph, captured on its first use; a capture that fails turns the graphs off for good.
void Dflash2Drafter::run_part(int k, cudaStream_t s, bool extended) {
    const size_t nparts = (size_t) c_.layers + 2;
    if (graphs_ && parts_.size() == nparts) {
        const size_t slot = (k == c_.layers && extended) ? (size_t) c_.layers + 1 : (size_t) k;
        cudaGraphExec_t& g = parts_[slot];
        if (!g) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                part(k, s, nullptr, extended);
                ok = cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_ = false;
                basalt::log::warn("basalt dflash2", "the drafter's graphs failed to capture; it launches its kernels one by one");
            }
        }
        if (g && cudaGraphLaunch(g, s) == cudaSuccess) return;
        (void) cudaGetLastError();
        graphs_ = false;
    }
    part(k, s, nullptr, extended);
}

bool Dflash2Drafter::draft_parity(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                                  const kernels::CandidateDraw* draw_in) {
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    if (!draft_ok(cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s), err)) return false;
    const int32_t* pos3 = tok_ + 1;
    if (vocab_map_.on() && !send_vocab(&anchor, 1, s, err)) return false;
    if (extended_map_ != nullptr && !send_extended(&anchor, 1, s, err)) return false;
    const bool extended = extended_map_ != nullptr && (size_t) sess < coverage_.size() &&
                          coverage_[(size_t) sess].observe(pos, B, is_added(anchor));
    if (!draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s), err)) return false;

    Dflash2ParityStepData d;
    d.step = parity_steps_dumped_;
    d.session = sess;
    d.anchor_tok = anchor;
    d.kv_pos = pos;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        d.min_pos = std::min(from_[(size_t) sess], pos);
    }
    d.block_size = B;
    d.layers = c_.layers;
    d.hidden_size = N;
    d.n_targets = (int) c_.targets.size();
    d.target_layers = c_.targets;
    d.hc_mean = c_.hc_mean;
    d.mask_token_id = c_.mask_id;
    d.window = c_.window;
    d.causal = c_.causal;
    d.heads = c_.n_head;
    d.kv_heads = c_.n_kv;
    d.head_dim = c_.head_dim;
    d.ff = c_.ff;
    d.rope_theta = c_.theta;
    d.eps = c_.eps;
    d.conv_group = c_.conv_group;
    d.rank = c_.rank;
    d.top_k = c_.top_k;
    d.vocab_size = n_vocab_;
    d.draft_vocab_active = vocab_map_.on();
    d.draft_vocab_extended = extended && extended_map_ != nullptr;
    d.draft_vocab_rows = d.draft_vocab_extended ? extended_rows_ : (vocab_map_.on() ? vocab_map_.rows() : n_vocab_);
    d.fc_fmt = fmt_name(fc_.fmt);
    d.block_fmt = L_.empty() ? "UNKNOWN" : fmt_name(L_[0].q.fmt);
    d.sampled = draw_in != nullptr && draw_in->temperature > 0.0f;
    d.temperature = d.sampled ? draw_in->temperature : 0.0f;

    d.block_tokens.assign((size_t) B, c_.mask_id);
    d.block_tokens[0] = anchor;
    d.embed_out.resize((size_t) B * (size_t) N);
    d.layer_outs.resize((size_t) c_.layers);

    native_embed()->gather_dev(tok_, 1, x_, s);
    if (!draft_ok(cudaMemcpyAsync(d.embed_out.data(), x_, d.embed_out.size() * sizeof(float), cudaMemcpyDeviceToHost, s), err))
        return false;

    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        {
            const kernels::PdlScope pdl(true, true);
            pre_attn(l, s, l > 0);
        }
        {
            const kernels::PdlScope pdl(true, true);
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                     pos, s, c_.head_dim, false, cap_);
            kernels::GqaWindowSeg gs;
            gs.k_cache = rg.k;
            gs.v_cache = rg.v;
            gs.pos0 = pos;
            gs.T = B;
            gs.hi = pos + B;
            gs.window = c_.window;
            gs.cap = cap_;
            gs.causal = c_.causal;
            gs.min_pos = d.min_pos;
            kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                          static_cast<uint16_t*>(act_));
        }
        {
            const kernels::PdlScope pdl(true, true);
            post_attn(l, s);
        }
        d.layer_outs[(size_t) l].resize((size_t) B * (size_t) N);
        if (!draft_ok(cudaMemcpyAsync(d.layer_outs[(size_t) l].data(), x_, (size_t) B * (size_t) N * sizeof(float),
                                      cudaMemcpyDeviceToHost, s), err))
            return false;
    }

    {
        const kernels::PdlScope pdl(true, true);
        head_pick(s, draw_in, extended);
    }
    if (!draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err))
        return false;

    // Row 0 post-final-norm (head_pick normed rows 1..B-1 into xn_, leaving x_ untouched and act_/tmp_ idle).
    d.final_norm.resize((size_t) B * (size_t) N);
    wg::norm_pack(x_, norm_, c_.eps, N, 1, act_, tmp_, s);
    d.sel_hidden.resize((size_t) D1 * (size_t) c_.rank);
    std::vector<float> lp_host((size_t) D1 * (size_t) kernels::kLogprobStride);
    if (!draft_ok(cudaMemcpyAsync(d.final_norm.data(), tmp_, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(d.final_norm.data() + (size_t) N, xn_, (size_t) D1 * (size_t) N * sizeof(float),
                                  cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(d.sel_hidden.data(), selh_, d.sel_hidden.size() * sizeof(float), cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(lp_host.data(), lp_, lp_host.size() * sizeof(float), cudaMemcpyDeviceToHost, s), err))
        return false;
    if (topk_scr_ == nullptr && logits_ != nullptr) {
        d.draft_logits.resize((size_t) D1 * (size_t) n_vocab_);
        if (!draft_ok(cudaMemcpyAsync(d.draft_logits.data(), logits_, d.draft_logits.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, s), err))
            return false;
    }
    if (!draft_ok(cudaStreamSynchronize(s), err)) return false;
    scratch_in_flight_ = false;

    d.selector_ids.resize((size_t) D1 * (size_t) c_.top_k);
    d.selector_scores.resize((size_t) D1 * (size_t) c_.top_k);
    for (int r = 0; r < D1; ++r) {
        const float* row = lp_host.data() + (size_t) r * (size_t) kernels::kLogprobStride;
        const float lse = row[1];   // 0.0f for head_topk; logsumexp for row_logprobs
        for (int j = 0; j < c_.top_k; ++j) {
            int32_t id = -1;
            std::memcpy(&id, &row[2 + 2 * j], sizeof(int32_t));
            d.selector_ids[(size_t) r * (size_t) c_.top_k + (size_t) j] = id;
            d.selector_scores[(size_t) r * (size_t) c_.top_k + (size_t) j] = row[3 + 2 * j] + lse;
        }
    }
    d.drafted_tokens.assign(h_ids_, h_ids_ + D1);
    d.drafted_conf.assign(h_conf_, h_conf_ + D1);

    {
        std::lock_guard<std::mutex> pguard(parity_mu_);
        if ((size_t) sess < parity_shadow_.size() && parity_shadow_[(size_t) sess].ready()) {
            parity_shadow_[(size_t) sess].extract(d.min_pos, pos, c_.window, d.taps, d.ctx, d.ctx_pos0, d.ctx_rows,
                                                  &d.ctx_missing_rows);
        } else {
            d.ctx_pos0 = std::max(d.min_pos, pos - (int64_t) c_.window);
            d.ctx_rows = std::max<int64_t>(0, pos - d.ctx_pos0);
            d.ctx_missing_rows = d.ctx_rows;
        }
    }

    if (!write_dflash2_parity_step(parity_dir_, d, err)) return false;
    parity_index_.push_back({d.step, d.kv_pos, d.anchor_tok, d.layers, d.top_k, d.drafted_tokens, d.selector_ids});
    if (!write_dflash2_parity_index(parity_dir_, parity_index_, err)) return false;
    ++parity_steps_dumped_;
    if (parity_steps_dumped_ >= parity_max_steps_) {
        std::lock_guard<std::mutex> pguard(parity_mu_);
        for (auto& sh : parity_shadow_) sh.release();
        parity_shadow_.clear();
        basalt::log::info("basalt dflash2", "df2_parity_dump completed %d/%d steps in %s",
                          parity_steps_dumped_, parity_max_steps_, parity_dir_.c_str());
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    if (parity_dump_pending()) return draft_parity(sess, anchor, pos, s, err, draw_in);
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    if (!draft_ok(cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s), err)) return false;
    const int32_t* pos3 = tok_ + 1;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !send_vocab(&anchor, 1, s, err)) return false;
    if (extended_map_ != nullptr && !send_extended(&anchor, 1, s, err)) return false;
    const bool extended = extended_map_ != nullptr && (size_t) sess < coverage_.size() &&
                          coverage_[(size_t) sess].observe(pos, B, is_added(anchor));
    if (!draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s), err)) return false;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        run_part(l, s);
        // attention, between the convolution's two halves: the session's rings and the position, so outside the graphs
        const kernels::PdlScope pdl(true, true);
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        { std::lock_guard<std::mutex> guard(from_mu_); gs.min_pos = std::min(from_[(size_t) sess], pos); }
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act_));
    }
    // a sampled draft draws per request, so its head runs outside the graphs
    if (draw_in != nullptr && draw_in->temperature > 0.0f) part(c_.layers, s, draw_in, extended);
    else run_part(c_.layers, s, extended);
    if (!draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Only a completed solo draft warms the kernels used by the part graphs.
    if (parts_.empty()) parts_.assign((size_t) c_.layers + 2, nullptr);
    ++rounds;
    return true;
}

int Dflash2Drafter::batch_block(int count) const {
    const int rows = basalt::kernels::kVerifyMaxT / std::max(1, count);
    const int per = rows >= 2 && basalt::kernels::kVerifyMaxT % std::max(1, count) != 0 ? rows + 1 : rows;
    return std::max(2, std::min(c_.block, 1 + per));
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err, const kernels::CandidateDraw* draws, int out_bank) {
    if (head_ == nullptr || !batch_plan_valid(sess, count)) {
        err = "dflash2: invalid batch draft slots or missing head";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (!has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = batch_synced_ = false;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    const auto t0 = std::chrono::steady_clock::now();
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
        err = "dflash2: waiting on lane-0 event failed";
        return false;
    }
    if (vocab_map_.on() && !send_vocab(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    if (extended_map_ != nullptr && !send_extended(anchor, count, s, err)) return false;
    blk_ = batch_block(count);
    const bool extended = count == 1 && extended_map_ != nullptr && (size_t) sess[0] < coverage_.size() &&
                          coverage_[(size_t) sess[0]].observe(pos[0], blk_, is_added(anchor[0]));
    const int pass = pass_slots(blk_);
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err,
                        draws != nullptr ? draws + i0 : nullptr, out_bank, extended))
            return false;
    batch_count_ = count;
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return false;
        }
        lane0_ev_recorded_ = true;
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// Static-shaped body of draft_pass up through sel_h + head_topk: captured per active slot-set key `[out0, sess[0..count-1]]`
// when use_pos_dev is true (reading each slot's position from the uploaded device pos3 buffer).
bool Dflash2Drafter::emit_draft_pass(const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev,
                                     cudaStream_t s, std::string& err, bool extended, Dflash2ParityStepData* parity) {
    const int B = blk_, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    if (!draft_ok(cudaMemcpyAsync(tok_, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, s), err)) return false;
    if (count == 1 && mask_x_set_) {
        native_embed()->gather_dev(tok_, 1, x_, s);
        // The warmup pass already gathered the mask rows. Only the anchor changes on solo drafts.
        if (!draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * sizeof(float), cudaMemcpyDeviceToDevice, s), err))
            return false;
    } else {
        native_embed()->gather_dev(tok_, RB, x_, s);
    }
    if (parity != nullptr) {
        parity->embed_out.resize((size_t) B * (size_t) N);
        parity->layer_outs.resize((size_t) c_.layers);
        if (!draft_ok(cudaMemcpyAsync(parity->embed_out.data(), x_, parity->embed_out.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, s), err))
            return false;
    }
    const int32_t* pos3 = tok_ + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        if (l == 0) wg::norm_pack(x_, D.attn_norm, c_.eps, N, RB, act_, xn_, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_a, act_, RB, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q_, kb_, vb_};
            gemm(w, r, y, 3, N, act_, RB, lane_[0].ws, s);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            if (use_pos_dev) {
                ps.cell0[i] = pos3 + (size_t) (i * B) * 3;
                ps.cell_host[i] = 0;
            } else {
                ps.cell_host[i] = pos[i];
            }
            kernels::GqaWindowSeg& g = gs[i];
            g = kernels::GqaWindowSeg{};
            g.k_cache = rg.k;
            g.v_cache = rg.v;
            g.pos0 = use_pos_dev ? 0 : pos[i];
            g.T = B;
            g.hi = use_pos_dev ? B : pos[i] + B;
            g.window = c_.window;
            g.cap = cap_;
            g.causal = c_.causal;
            { std::lock_guard<std::mutex> guard(from_mu_);
              g.min_pos = use_pos_dev ? 0 : std::min(from_[(size_t) sess[i]], pos[i]); }
            g.pos_dev = use_pos_dev ? pos3 + (size_t) (i * B) * 3 : nullptr;
        }
        kernels::attn_qk_prepare_segs(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, c_.n_head, c_.n_kv, qo_, ps, s,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, gs, count, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, AQ, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        kernels::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, x_, D.post_norm, c_.eps, act_, xn_,
                                         RB, N, c_.conv_group, 0, s, &segs);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn_};
            gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
        }
        kernels::dyn_conv2_bf16(xn_, dyn_, 4LL * groups, D.base_f, act_, RB, N, c_.conv_group, s, &segs);
        const bool fuse_sw = df2_swiglu_fuse_on_ && D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4;
        const void* down_act = act_;
        if (fuse_sw) {
            wg::Call cl;
            cl.fmt = wg::Format::Nvfp4;
            cl.K = N;
            cl.n = 2;
            cl.epi = wg::Epilogue::SwiGLU;
            cl.act_out = g_;
            cl.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
            cl.m[1] = {D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
            wg::gemm(cl, act_, RB, lane_[0].ws, s);
            down_act = g_;
        } else {
            const Mat* w[2] = {&D.gate, &D.up};
            const int64_t r[2] = {c_.ff, c_.ff};
            float* y[2] = {g_, u_};
            gemm(w, r, y, 2, N, act_, RB, lane_[0].ws, s, kernels::q8mma::Table::SwiGLU);
            kernels::swiglu_bf16(g_, u_, act_, RB, c_.ff, c_.ff, s);
        }
        {
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp_};
            gemm(w, r, y, 1, c_.ff, down_act, RB, lane_[0].ws, s, kernels::q8mma::Table::Projection);
        }
        // with the norm of what reads the residual next: the next layer's attention, or the head (rows 1 .. B - 1 of each block
        // are the candidates)
        kernels::dyn_conv2_add_norm_pack(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, x_,
                                         l + 1 < c_.layers ? L_[(size_t) l + 1].attn_norm : norm_, c_.eps, act_, xn_, RB, N,
                                         c_.conv_group, 0, s, &segs);
        if (parity != nullptr) {
            parity->layer_outs[(size_t) l].resize((size_t) B * (size_t) N);
            if (!draft_ok(cudaMemcpyAsync(parity->layer_outs[(size_t) l].data(), x_, (size_t) B * (size_t) N * sizeof(float),
                                          cudaMemcpyDeviceToHost, s), err))
                return false;
        }
    }
    if (parity != nullptr) {
        parity->final_norm.resize((size_t) B * (size_t) N);
        if (!draft_ok(cudaMemcpyAsync(parity->final_norm.data(), xn_, parity->final_norm.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, s), err))
            return false;
    }
    // the selector's projection
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, s);
    }
    if (parity != nullptr) {
        parity->sel_hidden.resize((size_t) D1 * (size_t) c_.rank);
        if (!draft_ok(cudaMemcpyAsync(parity->sel_hidden.data(), selh_ + (size_t) c_.rank,
                                      parity->sel_hidden.size() * sizeof(float), cudaMemcpyDeviceToHost, s), err))
            return false;
    }
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        const bool use_ext = extended && extended_map_ != nullptr;
        const int32_t* map = use_ext ? extended_map_ : vocab_map_.map();
        const void* scr = use_ext ? extended_screen_ : vocab_map_.screen();
        const int64_t rows = use_ext ? extended_rows_ : (vocab_map_.on() ? vocab_map_.rows() : n_vocab_);
        if (scr != nullptr)
            kernels::head_topk::run_screened(static_cast<const uint16_t*>(act_), count * D1, B, D1, scr, i8_planes_,
                                             i8_scales_, map, rows, lp_, kernels::kLogprobStride, topk_scr_, s);
        else
            kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_planes_, i8_scales_, map,
                                    rows, lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, s);
            head_logits(hq_, D1, s);
            if (parity != nullptr && i == 0 && logits_ != nullptr) {
                parity->draft_logits.resize((size_t) D1 * (size_t) n_vocab_);
                if (!draft_ok(cudaMemcpyAsync(parity->draft_logits.data(), logits_, parity->draft_logits.size() * sizeof(float),
                                              cudaMemcpyDeviceToHost, s), err))
                    return false;
            }
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, s);
        }
    }
    pdl.reset();
    return true;
}

// the card has room for another captured graph
Dflash2Drafter::GraphRoom Dflash2Drafter::graph_room(bool solo) {
    size_t vfree = 0, vtot = 0;
    const int64_t min_mb = (int64_t) basalt::core::exp_flag(
        "df_graph_min_mb", (double) graph_default_min_mib(solo, basalt::platform::gpu_memory_pages()));
    const cudaError_t status = basalt::core::gpu_mem_info(&vfree, &vtot);
    return graph_room_from(status, vfree, min_mb);
}

bool Dflash2Drafter::graph_position_ok(int sess, int64_t pos, int block) {
    // Graph attention uses a zero floor. A copied prefix can still need a clamped window.
    std::lock_guard<std::mutex> guard(from_mu_);
    return Dflash2GraphCache::position_ok(pos, block, c_.window, from_[(size_t) sess]);
}

bool Dflash2Drafter::solo_batch_ready(int sess, int64_t pos) {
    if (parity_dump_pending()) return false;
    // Keep shared lanes on their stream fences and the graph-off diagnostic on its eager path.
    if (mapped_shared_ || !df_batch_graph_on_) return true;
    if (sess < 0 || (size_t) sess >= rings_.size() || topk_scr_ == nullptr) return false;
    const int block = batch_block(1);
    if (!graph_position_ok(sess, pos, block)) return false;
    return graph_cache_.solo_ready(sess, block);
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, const kernels::CandidateDraw* draws, int out_bank, bool extended) {
    const int B = blk_, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    bool pos_ok = true;
    for (int i = 0; i < count; ++i) {
        // The read thread may have raised the floor since the solo dispatch check.
        if (!graph_position_ok(sess[i], pos[i], B)) pos_ok = false;
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    }
    if (count == 1 && !mask_x_set_) {
        const int full_d1 = c_.block - 1;
        const std::vector<int32_t> mk((size_t) full_d1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) full_d1 * 4, cudaMemcpyHostToDevice, s), err))
            return false;
        native_embed()->gather_dev(tok_ + 1, full_d1, mask_x_, s);
        mask_x_set_ = true;
    }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        auto* bg = graph_cache_.admit(out0, B, sess, count, extended);
        if (bg != nullptr && bg->exec != nullptr) {
            if (cudaGraphLaunch(bg->exec, s) == cudaSuccess) {
                launched_graph = true;
            } else {
                const cudaError_t le = cudaGetLastError();
                basalt::log::warn("basalt dflash2", "batch draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le));
                cudaGraphExecDestroy(bg->exec);
                bg->exec = nullptr;
            }
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            const bool solo = count == 1;
            const GraphRoom room = graph_room(solo);
            if (!room.ok) {
                (void) cudaGetLastError();
                if (solo && !solo_graph_warned_) {
                    solo_graph_warned_ = true;
                    if (room.status != cudaSuccess) {
                        basalt::log::warn("basalt dflash2",
                                          "session %d's draft graph skipped (gpu_mem_info failed: %s); its parts run",
                                          sess[0], cudaGetErrorString(room.status));
                    } else {
                        basalt::log::warn("basalt dflash2",
                                          "session %d's draft graph skipped (%zu MiB free, need %lld MiB); its parts run",
                                          sess[0], room.free_bytes >> 20, (long long) room.min_mib);
                    }
                }
            } else if (!draft_ok(cudaStreamSynchronize(s), err)) {
                return false;
            } else if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                kernels::pdl_count() = 0;
                const bool emitted = emit_draft_pass(sess, pos, count, out0, true, s, err, extended);
                const long pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                if (!emitted) {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    return false;
                }
                cudaGraphExec_t exec = nullptr;
                size_t nnodes = 0;
                if (ce == cudaSuccess && graph != nullptr) {
                    (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    graph = nullptr;
                    if (ie == cudaSuccess && exec != nullptr && cudaGraphUpload(exec, s) == cudaSuccess) {
                        if (!draft_ok(cudaStreamSynchronize(s), err)) {
                            cudaGraphExecDestroy(exec);
                            return false;
                        }
                        bg->exec = exec;
                        basalt::log::info("basalt dflash2", "captured batch draft graph (count=%d, %s, %zu nodes, %ld PDL)",
                                          count, extended ? "extended" : "base", nnodes, pdl_n);
                        if (cudaGraphLaunch(exec, s) == cudaSuccess) launched_graph = true;
                    } else {
                        (void) cudaGetLastError();
                        if (exec != nullptr) cudaGraphExecDestroy(exec);
                    }
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    const bool capture_parity = (out0 == 0 && parity_dump_pending());
    Dflash2ParityStepData parity_step;
    if (!launched_graph && !emit_draft_pass(sess, pos, count, out0, false, s, err, extended,
                                            capture_parity ? &parity_step : nullptr))
        return false;
    const int bk = mapped_shared_ ? (out_bank & 1) : 0;
    const kernels::CandidateDraw* d_draws = nullptr;
    if (draws != nullptr) {
        kernels::CandidateDraw* hd = h_draws_ + out0;
        for (int i = 0; i < count; ++i) {
            hd[i] = draws[i];
            bind_draw_bank(hd[i], sess, i, D1, c_.top_k, q_ids_bank_[bk], q_p_bank_[bk]);
        }
        if (!draft_ok(cudaMemcpyAsync(d_draws_ + out0, hd, (size_t) count * sizeof(*hd), cudaMemcpyHostToDevice, s), err)) return false;
        d_draws = d_draws_ + out0;
    }
    int32_t* pass_ids = ids_bank_[bk] + (size_t) out0 * (size_t) D1;
    float* pass_conf = conf_ + (size_t) out0 * (size_t) D1;
    kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                  pred_, succ_, c_.rank, tok_, D1, pass_ids, pass_conf, count, (int64_t) B * kernels::kLogprobStride,
                                  (int64_t) B * c_.rank, B, D1, s, {col_of_, pred_all_, succ_all_}, d_draws, pair_weight_);
    if (!draft_ok(cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, pass_ids, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, pass_conf, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (capture_parity) {
        std::vector<float> lp_host((size_t) D1 * (size_t) kernels::kLogprobStride);
        if (!draft_ok(cudaMemcpyAsync(lp_host.data(), lp_ + (size_t) kernels::kLogprobStride,
                                      lp_host.size() * sizeof(float), cudaMemcpyDeviceToHost, s), err) ||
            !draft_ok(cudaStreamSynchronize(s), err))
            return false;
        parity_step.step = parity_steps_dumped_;
        parity_step.session = sess[0];
        parity_step.anchor_tok = anchor[0];
        parity_step.kv_pos = pos[0];
        {
            std::lock_guard<std::mutex> guard(from_mu_);
            parity_step.min_pos = std::min(from_[(size_t) sess[0]], pos[0]);
        }
        parity_step.block_size = B;
        parity_step.layers = c_.layers;
        parity_step.hidden_size = n_embd_;
        parity_step.n_targets = (int) c_.targets.size();
        parity_step.target_layers = c_.targets;
        parity_step.hc_mean = c_.hc_mean;
        parity_step.mask_token_id = c_.mask_id;
        parity_step.window = c_.window;
        parity_step.causal = c_.causal;
        parity_step.heads = c_.n_head;
        parity_step.kv_heads = c_.n_kv;
        parity_step.head_dim = c_.head_dim;
        parity_step.ff = c_.ff;
        parity_step.rope_theta = c_.theta;
        parity_step.eps = c_.eps;
        parity_step.conv_group = c_.conv_group;
        parity_step.rank = c_.rank;
        parity_step.top_k = c_.top_k;
        parity_step.vocab_size = n_vocab_;
        parity_step.draft_vocab_active = vocab_map_.on();
        parity_step.draft_vocab_extended = extended && extended_map_ != nullptr;
        parity_step.draft_vocab_rows =
            parity_step.draft_vocab_extended ? extended_rows_ : (vocab_map_.on() ? vocab_map_.rows() : n_vocab_);
        parity_step.fc_fmt = fmt_name(fc_.fmt);
        parity_step.block_fmt = L_.empty() ? "UNKNOWN" : fmt_name(L_[0].q.fmt);
        parity_step.sampled = draws != nullptr && draws[0].temperature > 0.0f;
        parity_step.temperature = parity_step.sampled ? draws[0].temperature : 0.0f;
        parity_step.block_tokens.assign((size_t) B, c_.mask_id);
        parity_step.block_tokens[0] = anchor[0];
        parity_step.selector_ids.resize((size_t) D1 * (size_t) c_.top_k);
        parity_step.selector_scores.resize((size_t) D1 * (size_t) c_.top_k);
        for (int r = 0; r < D1; ++r) {
            const float* row = lp_host.data() + (size_t) r * (size_t) kernels::kLogprobStride;
            const float lse = row[1];
            for (int j = 0; j < c_.top_k; ++j) {
                int32_t id = -1;
                std::memcpy(&id, &row[2 + 2 * j], sizeof(int32_t));
                parity_step.selector_ids[(size_t) r * (size_t) c_.top_k + (size_t) j] = id;
                parity_step.selector_scores[(size_t) r * (size_t) c_.top_k + (size_t) j] = row[3 + 2 * j] + lse;
            }
        }
        parity_step.drafted_tokens.assign(h_ids_, h_ids_ + D1);
        parity_step.drafted_conf.assign(h_conf_, h_conf_ + D1);
        {
            std::lock_guard<std::mutex> pguard(parity_mu_);
            if ((size_t) sess[0] < parity_shadow_.size() && parity_shadow_[(size_t) sess[0]].ready()) {
                parity_shadow_[(size_t) sess[0]].extract(parity_step.min_pos, pos[0], c_.window, parity_step.taps,
                                                         parity_step.ctx, parity_step.ctx_pos0, parity_step.ctx_rows,
                                                         &parity_step.ctx_missing_rows);
            } else {
                parity_step.ctx_pos0 = std::max(parity_step.min_pos, pos[0] - (int64_t) c_.window);
                parity_step.ctx_rows = std::max<int64_t>(0, pos[0] - parity_step.ctx_pos0);
                parity_step.ctx_missing_rows = parity_step.ctx_rows;
            }
        }
        if (!write_dflash2_parity_step(parity_dir_, parity_step, err)) return false;
        parity_index_.push_back({parity_step.step, parity_step.kv_pos, parity_step.anchor_tok, parity_step.layers,
                                 parity_step.top_k, parity_step.drafted_tokens, parity_step.selector_ids});
        if (!write_dflash2_parity_index(parity_dir_, parity_index_, err)) return false;
        ++parity_steps_dumped_;
        if (parity_steps_dumped_ >= parity_max_steps_) {
            std::lock_guard<std::mutex> pguard(parity_mu_);
            for (auto& sh : parity_shadow_) sh.release();
            parity_shadow_.clear();
            basalt::log::info("basalt dflash2", "df2_parity_dump completed %d/%d steps in %s",
                              parity_steps_dumped_, parity_max_steps_, parity_dir_.c_str());
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    if (gen == 0 || gen != launch_gen_ || batch_failed_ || i < 0 || i >= batch_count_) {
        err = "dflash2: unavailable batch draft readback";
        return false;
    }
    if (!batch_synced_) {
        scratch_in_flight_ = false;
        batch_failed_ = !draft_ok(cudaStreamSynchronize(s), err);
        if (batch_failed_) return false;
        batch_synced_ = true;
    }
    const int D1 = blk_ - 1, n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    out_n = n;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    scratch_in_flight_ = false;
    if (!draft_ok(cudaStreamSynchronize(s), err)) return false;
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    out_n = n;
    return true;
}

}  // namespace basalt::core

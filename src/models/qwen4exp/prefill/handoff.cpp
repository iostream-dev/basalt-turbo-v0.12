#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <future>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {
// Prefill instances whose active on_chunk callback does not read R_rows (defaults to true for any unlisted instance).
std::mutex g_on_chunk_rows_mu;
std::vector<const Prefill*> g_on_chunk_no_rows;
}  // namespace

void set_on_chunk_needs_rows(const Prefill* p, bool needs_rows) {
    if (p == nullptr) return;
    std::lock_guard<std::mutex> lk(g_on_chunk_rows_mu);
    const auto it = std::find(g_on_chunk_no_rows.begin(), g_on_chunk_no_rows.end(), p);
    if (needs_rows) {
        if (it != g_on_chunk_no_rows.end()) g_on_chunk_no_rows.erase(it);
    } else if (it == g_on_chunk_no_rows.end()) {
        g_on_chunk_no_rows.push_back(p);
    }
}

bool get_on_chunk_needs_rows(const Prefill* p) {
    if (p == nullptr) return true;
    std::lock_guard<std::mutex> lk(g_on_chunk_rows_mu);
    return std::find(g_on_chunk_no_rows.begin(), g_on_chunk_no_rows.end(), p) == g_on_chunk_no_rows.end();
}

int Prefill::Run::Chunk::finish() {
    if (!ple_land()) return -1;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
    if (issuer.joinable()) {
        issuer.join();
        if (!seq.empty()) {
            // If dead-tail early exit set a_stop, issuer may have stopped at a_consumed + m.ring; wait on the
            // consumed prefix (or index 0 when consumed == 0) so we never hang yet still surface any issuer error.
            const size_t check_idx = a_stop.load(std::memory_order_acquire)
                                         ? (consumed > 0 ? consumed - 1 : 0)
                                         : (seq.size() - 1);
            if (!wait_issued(check_idx)) return -1;
        }
        owner.stats_.ms_experts_host += iss_ms;
        owner.stats_.experts_streamed += iss_streamed;
        owner.stats_.experts_dma += iss_dma;
    }
    owner.stats_.tokens += T;
    // TP=2 aliases m.mixed/m.mixed_bf into the upper half of m.R; stash them in idle m.region before r_widen when tap_dump needs them.
    if (owner.capture_final_mixed() && owner.next_ == nullptr && m.tp_sync != nullptr) {
        const auto align256 = [](size_t b) -> size_t { return (b + 255u) & ~(size_t) 255u; };
        const size_t f32_b = (size_t) T * (size_t) N * sizeof(float);
        const size_t bf16_b = (size_t) T * (size_t) N * sizeof(uint16_t);
        const size_t off_bf = align256(f32_b);
        const size_t off_end = align256(off_bf + bf16_b);
        if (m.region != nullptr && off_end <= m.region_bytes) {
            float* dst_f32 = reinterpret_cast<float*>(m.region);
            uint16_t* dst_bf = reinterpret_cast<uint16_t*>(m.region + off_bf);
            if (cudaMemcpyAsync(dst_f32, m.mixed, f32_b, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess ||
                cudaMemcpyAsync(dst_bf, m.mixed_bf, bf16_b, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                err = std::string("prefill: tap_dump TP stash failed: ") + cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            m.final_mixed_f32 = dst_f32;
            m.final_mixed_bf16 = dst_bf;
            m.final_scratch_off = off_end;
        } else {
            m.final_mixed_f32 = nullptr;
            m.final_mixed_bf16 = nullptr;
            m.final_scratch_off = 0;
        }
    }
    // the rows leave the chunk in FP32 only when a next stage, kept chunk, or row-reading on_chunk consumes them
    const bool chunk_needs_rows = owner.on_chunk && owner.on_chunk_needs_rows && get_on_chunk_needs_rows(&owner);
    const bool need_rows = owner.next_ != nullptr || owner.keep_last_ || chunk_needs_rows;
    if (need_rows) r_widen(m.Rb, T * D, m.cs);
    core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
    if (owner.next_ != nullptr && owner.keep_last_ && c0 + T >= n) return 0;   // kept: its later layers run on this card next
    // `keep_here` is a pure split-cutoff predicate evaluated before stream sync (it does not inspect published host KV).
    if (owner.next_ != nullptr && owner.keep_last_ && owner.keep_here && owner.keep_here(p0 + T)) return 1;   // kept, and the run ends with it
    if (owner.next_ != nullptr) {
        if (T > m.hand_rows || m.hand[owner.hand_buf_] == nullptr) {
            err = "prefill: the layer split's hand-off buffers are too small for the chunk";
            return -1;
        }
        // The current hand-off slot was used two chunks ago.
        float* h = m.hand[owner.hand_buf_];
        if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
            cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (owner.on_stage_chunk && m.history_busy && !m.sync_history_copy(err)) return -1;
        // Wait only for the DIRECT successor's previous chunk. That successor
        // may already have forwarded its older chunk to later GPUs.
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.next_run_.valid() && !owner.next_run_.get()) { err = owner.next_err_; return -1; }
        owner.next_err_.clear();
        owner.next_->hand_in_ = h;
        owner.next_->single_chunk_ = single_chunk;
        if (!owner.df_layers_.empty() && owner.df_taps_ != nullptr) owner.next_->df_taps_ = owner.df_taps_;
        if (!owner.df_taps_ring_.empty()) owner.df_tap_slot_ = (owner.df_tap_slot_ + 1) % owner.df_taps_ring_.size();
        owner.next_run_ = std::async(std::launch::async, [&owner = owner, tokens = tokens, c0 = c0, T = T, p0 = p0] {
            return owner.next_->run_impl(tokens + c0, T, p0, owner.next_err_);
        });
        owner.hand_buf_ ^= 1;
        return 0;   // the last stage reports the chunk (on_chunk)
    }
    if (owner.on_chunk || owner.on_stage_chunk) {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (m.history_busy && !m.sync_history_copy(err)) return -1;
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.on_chunk && !owner.on_chunk(chunk_needs_rows ? m.R : nullptr, T, p0, err)) return -1;
    }
    return 0;
}

}  // namespace basalt::prefill

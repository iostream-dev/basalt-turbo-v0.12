// src/program/serve/session_runtime.hpp - the shared server over a model's ModelSession: one token per window.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "media_cache.hpp"
#include "prompt_parts.hpp"
#include "prompt_window.hpp"
#include "sfx_sync_task.hpp"
#include "decode_loop.hpp"
#include "basalt_version.h"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>
#include <type_traits>

namespace basalt::program::serve {

namespace detail {
template <class T, class = void>
struct HasSamplerRelaxP : std::false_type {};
template <class T>
struct HasSamplerRelaxP<T, std::void_t<decltype(std::declval<T&>().relax_p)>> : std::true_type {};

template <class P>
inline void set_sampler_relax_p(P& sp, float v) {
    if constexpr (HasSamplerRelaxP<P>::value) sp.relax_p = v;
    else { (void) sp; (void) v; }
}

template <class T, class = void>
struct HasSamplerRelaxSpecialFrom : std::false_type {};
template <class T>
struct HasSamplerRelaxSpecialFrom<T, std::void_t<decltype(std::declval<T&>().relax_special_from)>> : std::true_type {};

template <class P>
inline void set_sampler_relax_special_from(P& sp, int32_t v) {
    if constexpr (HasSamplerRelaxSpecialFrom<P>::value) sp.relax_special_from = v;
    else { (void) sp; (void) v; }
}

template <class T, class = void>
struct HasDefaultRelax : std::false_type {};
template <class T>
struct HasDefaultRelax<T, std::void_t<decltype(std::declval<const T&>().default_relax())>> : std::true_type {};

template <class S>
inline float session_default_relax(const S& s) {
    if constexpr (HasDefaultRelax<S>::value) return s.default_relax();
    else { (void) s; return 0.0f; }
}
}  // namespace detail

constexpr int32_t kEmbeddingsMagic = 0x31455653;
constexpr int32_t kMediaMagic = 0x31495653;

/// What a request's embeddings file has ahead of a picture's record or a video's `parts` records: its identity, which
/// stands for the rows in the conversation's picture keys. With `rows` > 0 no records follow: each part is `rows` rows
/// that a conversation held here has read (rows_needed names the media it does not).
struct MediaHead {
    int32_t magic = 0, parts = 0, rows = 0, zero = 0;
    uint64_t id = 0;
};

class SessionRuntime;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid. No rows: the request
/// named the picture only (MediaHead); `item` is its place among the request's pictures and videos.
struct Block {
    int64_t at = 0;
    int item = 0;
    std::shared_ptr<const std::vector<float>> rows;
    uint64_t hash = 0;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, basalt::core::ModelFile& file, std::string& error, basalt::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)) {}

    /// Joins the split-pipeline worker before any member is destroyed. Its stage 1 runs against the raw
    /// ModelSession* of sessions_ (make_job captures slot_session's pointers at launch), and every exit
    /// from execute() — run_requests' error return, an unwinding exception — destroys the members before
    /// ~Runtime's own stop_split_pipeline would join it: a use-after-free window on the error path.
    ~SessionRuntime() override { stop_split_pipeline(); }

    // session_engine.cpp
    int init_before_input() override;
    std::string identity_words() const;
    int init_after_input() override;
    void print_info() override;
    bool prompt_window_ready();
    bool read_window_ready();
    bool beside_window_ready();
    bool next_batch_window() override;
    bool swap_out(int b);
    bool swap_in(int b);
    basalt::model::Result preempt_for(int b, int64_t positions, basalt::model::Result refused);
    void sched_note();
    int sched_running_ = -1, sched_swapped_ = -1;
    int64_t preempted_total_ = 0, sched_preemptions_ = 0;   // preemptions since the start; as the last INFO line said
    std::string sched_which_;                                // the preempted slots the last INFO line named
    Clock::time_point swapped_room_since_{};                 // every active slot swapped with no room: grace before `room`
    bool slot_ready(int b) override { return (size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]; }
    basalt::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override;
    void sleep_command(bool down, std::string& e, std::string& reply) override;
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    MediaCache<Block> media_cache;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    // session_park.cpp
    size_t spill_to_disk(bool at_exit, size_t limit) override;
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const;
    bool park_idle_slot(int b);
    void park_idle_for(int exclude_session, int64_t kv_need);
    bool park_idle_engine(std::string&) override;
    double next_park_due() const override;
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override;
    bool slot_logit_bias() override { return sessions_[0]->slot_logit_bias(); }
    uint64_t adapter_id(const std::string& name, bool& known) override { return sessions_[0]->adapter_id(name, known); }
    bool adapter_decode_only(uint64_t id) const override { return sessions_[0]->adapter_decode_only(id); }
    bool restore_slot_checkpoint(int b, const ConvCheckpoint& c) override;
    LookupCounts lookup_counts() override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->weight_map(total, homes, routed);
    }
    // session_write.cpp
    std::vector<CardFacts> card_facts() override;
    bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, uint64_t adapter, std::string& e,
                 basalt::core::ConversationSegmentPool* pool = nullptr, bool reuse_restored = false);
    bool slot_park_fits(size_t bytes, std::vector<ConvCheckpoint>& cks, bool merge_solo, size_t warm_credit = 0,
                        std::optional<size_t>* tier_charge = nullptr);
    bool write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                            const std::vector<ConvCheckpoint>& cks, uint64_t adapter, std::string& e, bool* failed = nullptr);
    bool writes_beside(const basalt::core::ConversationSource& src) const;
    /// Writing between the slots' windows (write_beside): the most the write goes on before they run.
    static constexpr std::chrono::milliseconds kBesideWriteGap{100};
    static constexpr const char* kBesideFailed = "a batch window beside a disk-tier write failed";
    bool write_beside(basalt::core::ConversationSource& src, std::string& e, bool& failed);
    /// The least such a write puts on disk, for the disk tier's checks before anything makes room for it: the running
    /// state and the cells, before adding any checkpoint states.
    size_t least_written(int64_t positions) { return session().running_bytes() + session().cells_bytes(positions); }
    /// `refused_before`, when asked for, says whether the write was refused before it began - nothing written, no
    /// admission spent - which is what lets a park ask the route it did not take (park_asks_other_route).
    bool write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<ConvCheckpoint>& cks, uint64_t adapter, basalt::core::ConversationFloor floor,
                        const char* what, std::string& e,
                        bool say = true, bool* failed = nullptr, bool* refused_before = nullptr,
                        basalt::core::Admission* admit_why = nullptr);
    bool park_current(size_t held, int64_t kept) override;
    bool park_untiered(bool handoff);
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override;
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override;
    bool slots_share_cells() const override { return false; }
    int64_t idle_copy_limit() const override { return sessions_[0]->idle_copy_limit(); }
    bool slots_copy_checkpoints() const override {
        return sessions_[0]->copies_cells() || (conversations && conversations->enabled());
    }
    bool slots_share_prefixes() const override {
        return slots_copy_checkpoints() && sessions_[0]->shares_prompt_prefixes();
    }
    bool slot_copy_possible(int b, int64_t positions) override;
    bool checkpoint_copies(int b, int64_t positions) const override {
        if (b < 0 || (size_t) b >= bs.size() || bs.size() <= 1 || bs[(size_t) b].swapped || positions <= 0) return false;
        const auto& src = *sessions_[(size_t) b];
        return sessions_[b == 0 ? 1 : 0]->can_copy_cells_from(src, positions) ||
               (conversations && conversations->enabled() && src.cells_bytes(positions) > 0);
    }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt);
    basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos);
    bool running_state_fits(int64_t pos, size_t saved);
    // session_pool.cpp
    basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos);
    bool reserve_checkpoints();
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const;
    /// True when idle conversation `b` (a batch slot, -1: the solo session's) stayed in VRAM in its current idle spell because
    /// neither RAM nor the disk tier keeps it (pool_park's yield, park_idle_slot): deterministic refusals hold for the whole
    /// idle spell, while transient host-RAM admission refusals hold until kParkRetrySeconds elapses so yields do not thrash
    /// every window yet recover VRAM once host memory frees up.
    bool park_refused(int b, Clock::time_point now = Clock::now()) const {
        if (b >= 0) {
            const BSlot& sl = bs[(size_t) b];
            return idle_park_refused_at(sl.idle_busy, sl.park_noted, sl.park_refusal, sl.park_refused_wall, now,
                                        kParkRetrySeconds);
        }
        return idle_park_refused_at(solo_idle_busy, solo_park_noted, solo_park_refusal, solo_park_refused_wall, now,
                                    kParkRetrySeconds);
    }
    bool park_drop_due(int b, double now_busy) const {
        if (b >= 0) {
            const BSlot& sl = bs[(size_t) b];
            return idle_park_drop_due_at(sl.idle_busy, sl.park_noted, sl.park_refusal, sl.park_refused_busy,
                                         now_busy, kDropRefusedAfterBusy);
        }
        return idle_park_drop_due_at(solo_idle_busy, solo_park_noted, solo_park_refusal, solo_park_refused_busy,
                                     now_busy, kDropRefusedAfterBusy);
    }
    bool note_park_refusal(int b, double since, ParkRefusal kind, Clock::time_point now = Clock::now()) {
        double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
        ParkRefusal& prev = b >= 0 ? bs[(size_t) b].park_refusal : solo_park_refusal;
        Clock::time_point& at = b >= 0 ? bs[(size_t) b].park_refused_wall : solo_park_refused_wall;
        double& at_busy = b >= 0 ? bs[(size_t) b].park_refused_busy : solo_park_refused_busy;
        const bool same_spell = noted == since;
        const bool log = !same_spell || prev != kind;
        noted = since;
        if (kind == ParkRefusal::Permanent) {
            if (!same_spell || prev != ParkRefusal::Permanent) at_busy = busy_now();
        } else {
            at_busy = -1.0;
        }
        prev = kind;
        at = kind == ParkRefusal::HostRam ? now : Clock::time_point{};
        return log;
    }
    void clear_park_refusal(int b) {
        if (b >= 0) {
            bs[(size_t) b].park_noted = -1;
            bs[(size_t) b].park_refusal = ParkRefusal::None;
            bs[(size_t) b].park_refused_wall = {};
            bs[(size_t) b].park_refused_busy = -1.0;
        } else {
            solo_park_noted = -1;
            solo_park_refusal = ParkRefusal::None;
            solo_park_refused_wall = {};
            solo_park_refused_busy = -1.0;
        }
    }
    uint64_t idle_kv_bytes(int slot) const;
    bool pool_park(int b, bool yield, bool* failed = nullptr, int requester = -1, bool skip_ram = false);
    bool pool_trim_partials(int b);
    bool release_partials(int b);
    basalt::model::Result pool_admit(int b, int64_t positions, int64_t prompt_tokens = 0);
    basalt::model::Result pool_back(int b, int64_t positions, bool solo, bool force_yield = false, int64_t prompt_tokens = 0);
    bool pool_yield(int b, int64_t positions, bool solo, bool& failed, int64_t prompt_tokens = 0);
    bool expire_idle_conversations() override;
    bool pool_yield_read(int b, int64_t tokens);
    int pool_waiting() const;
    bool batch_running() const;

    basalt::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const basalt::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (basalt/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<basalt::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    /// The model's lookup fill cap (ModelSession::lookup_fill_cap): the proposals a wide window's prompt lookup may
    /// carry to replace a drafter's launch.
    int lookup_fill_cap() const { return sessions_[0]->lookup_fill_cap(); }
    std::optional<basalt::spec::SuffixDrafter> sfx;
    FILE* draft_log();
    // Cached tag token ids for opt-in thinking-only relaxed drafting (resolved lazily only when req_relax > 0).
    struct RelaxTokens {
        bool ready = false;
        int32_t think_open = -1;
        int32_t think_close = -1;
        int32_t call_open = -1;
        int32_t call_close = -1;
        int32_t special_from = 0;   // start of trailing special-token range (0 = unknown)
    };
    const RelaxTokens& relax_tokens() {
        if (!relax_tokens_.ready) {
            relax_tokens_.ready = true;
            if (text_tokenizer.loaded()) {
                const size_t nv = text_tokenizer.vocab_size();
                for (size_t i = 0; i < nv; ++i) {
                    const int32_t id = (int32_t) i;
                    const std::string& s = text_tokenizer.token_bytes(id);
                    const size_t sz = s.size();
                    if (sz < 7 || sz > 12) continue;
                    const bool sp = text_tokenizer.is_special(id);
                    if (sz == 7 && s == "<think>" && (relax_tokens_.think_open < 0 || sp))
                        relax_tokens_.think_open = id;
                    else if (sz == 8 && s == "</think>" && (relax_tokens_.think_close < 0 || sp))
                        relax_tokens_.think_close = id;
                    else if (sz == 11 && s == "<tool_call>" && (relax_tokens_.call_open < 0 || sp))
                        relax_tokens_.call_open = id;
                    else if (sz == 12 && s == "</tool_call>" && (relax_tokens_.call_close < 0 || sp))
                        relax_tokens_.call_close = id;
                }
                size_t tail = nv;
                while (tail > 0 && text_tokenizer.is_special((int32_t) (tail - 1))) --tail;
                if (tail < nv && tail > 0) relax_tokens_.special_from = (int32_t) tail;
            }
        }
        return relax_tokens_;
    }
    float default_relax() const { return detail::session_default_relax(*sessions_[0]); }
private:
    bool model_reply(long long reserve, int64_t slots, std::string* reply);
    bool memory_reply(long long reserve, int64_t slots, std::string* reply);

    std::optional<basalt::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    Clock::time_point room_beat_{};     // when the last bounded `WAIT` heartbeat went out while no slot could run
    basalt::model::LoadedModel& model_;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions_;
    int active_ = 0;
    bool in_window_ = false;   ///< next_batch_window runs: a write from a session in it holds every slot (no window nests)
    RelaxTokens relax_tokens_{};
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// Before each decode window, the model's upkeep a batch round runs before its windows (an adaptive expert tier follows
    /// what the windows route), outside the window's time. The prompt's last window is a read, as a batch admission's is,
    /// and while slots decode their rounds run it.
    struct TierStep {
        explicit TierStep(SessionRequest& q) : q_(q) {}
        void before_window(int, int, bool) {
            q_.round_ = {};
            if (!q_.first_window && !q_.rt_.batch_running()) q_.round_ = q_.rt_.session().round_begin(1);
        }
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
        SessionRequest& q_;
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    // session_request.cpp
    void decode_state_begin();
    void decode_stats_begin();
    int max_window() const { return rt_.session().max_window(); }
    int max_lookup_window() const { return rt_.session().max_lookup_window(); }
    int solo_copy_window() const { return rt_.session().solo_copy_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window();
    int64_t most_rows() const;
    void lookup_window(int& T, bool& from_sfx, int& sfx_match);
    /// Its copies count as sampled ones in the policy.
    bool sampled_copies() const { return !req_sp.greedy; }
    void fill_drafts(int T, bool from_sfx);
    bool window_held() const { return false; }
    bool is_tree_draft() const { return n_draft_ > 0 && conf_[0] > 1.5f; }
    int grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const;
    // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
    bool can_grammar_draft() const { return rt_.session().copy_drafts(); }
    void note_grammar_draft(bool pruned, bool added);
    bool can_continue_after_redraw(bool greedy) const { return tree_acc_ < 0 && (!own_drafts_ || greedy); }
    int before_window(int T, int64_t at);
    int32_t* history_stage();
    void upload_history(int) {}
    void mark_before_run() {
        const bool grammar_on = gguard != nullptr && gguard->on();
        const bool active = relax_on_ && relax_thinking_ && !relax_in_call_ && !first_window &&
                            !grammar_on && !script_guard.on && !req_bias_present && ppl == nullptr;
        detail::set_sampler_relax_p(req_sp, active ? req_relax : 0.0f);
    }
    bool run_window(int T, int e0, int&);
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    /// Initialize opt-in thinking-only relaxed acceptance state for this request (no-op when req_relax <= 0).
    void relax_begin() {
        relax_on_ = false;
        relax_thinking_ = false;
        relax_in_call_ = false;
        relax_think_open_ = -1;
        relax_think_close_ = -1;
        relax_close_seq_n_ = 0;
        relax_close_matched_ = 0;
        relax_call_open_ = -1;
        relax_call_close_ = -1;
        relaxed_kept_ = 0;
        detail::set_sampler_relax_p(req_sp, 0.0f);
        if (!(req_relax > 0.0f) || ppl != nullptr || req_bias_present || script_guard.on ||
            (gguard != nullptr && gguard->on()))
            return;
        const SessionRuntime::RelaxTokens& rt = rt_.relax_tokens();
        relax_think_open_ = rt.think_open;
        relax_think_close_ = req_think_close >= 0 ? req_think_close : rt.think_close;
        relax_close_seq_n_ = req_think_close_seq_n > 0 && req_think_close_seq_n <= 4 ? req_think_close_seq_n : 0;
        for (int i = 0; i < 4; ++i)
            relax_close_seq_[i] = i < relax_close_seq_n_ ? req_think_close_seq[i] : -1;
        relax_call_open_ = rt.call_open;
        relax_call_close_ = rt.call_close;
        relax_special_from_ = rt.special_from;
        // Require a known closing tag so relaxation ALWAYS snaps to exact at </think>.
        if (relax_think_close_ < 0 && relax_close_seq_n_ == 0) return;
        if (req_sp.think_close_id < 0 && relax_think_close_ >= 0)
            req_sp.think_close_id = relax_think_close_;
        detail::set_sampler_relax_special_from(req_sp, relax_special_from_);
        relax_on_ = true;
        size_t scan_from = 0;
        if (runtime_.o.turn_token >= 0) {
            for (size_t i = ids.size(); i-- > 0;) {
                if (ids[i] == runtime_.o.turn_token) { scan_from = i; break; }
            }
        } else if (ids.size() > 64) {
            scan_from = ids.size() - 64;
        }
        if (req_think_close >= 0 || req_think_close_seq_n > 0) relax_thinking_ = true;
        for (size_t i = scan_from; i < ids.size(); ++i)
            relax_step_token((int32_t) ids[i]);
    }
    void relax_note_forced(int a) {
        if (!relax_on_) return;
        if (a >= 0 && (size_t) a < outv.size()) relax_step_token(outv[(size_t) a]);
    }
    int accept_drafts(int T);
    /// Thinking-only host fallback when the backend's SamplerParams does not carry `relax_p` yet.
    /// Once `SamplerParams::relax_p` is wired into the Verifier (`sampling.cpp` / `sampler_tail.cuh`),
    /// the verifier handles relaxation directly with zero extra rescore pass and this returns `a` unchanged.
    int relax_accept_drafts(int T, int a) {
        if constexpr (detail::HasSamplerRelaxP<basalt::kernels::SamplerParams>::value) {
            (void) T;
            return a;
        } else {
            if (!relax_on_ || !relax_thinking_ || relax_in_call_ || tree_acc_ >= 0 || a >= T - 1 ||
                ppl != nullptr || req_bias_present || script_guard.on || hist_n > 0 ||
                (gguard != nullptr && gguard->on()))
                return a;
            // Only greedy (temp == 0) top-2 margin fallback on the host path without probe probabilities.
            const bool greedy = (req_sp.think_temperature >= 0.0f && req_sp.think_close_id >= 0)
                                    ? (req_sp.think_temperature <= 0.0f)
                                    : (req_sp.greedy || req_temperature <= 0.0f);
            if (!greedy) return a;
            const int n_rem = T - 1 - a;
            constexpr int S = basalt::kernels::kLogprobStride;
            std::vector<float> lp((size_t) n_rem * (size_t) S);
            if (!row_logprobs(a, n_rem, window.data() + a + 1, 2, lp.data())) return a;
            bool sim_think = relax_thinking_;
            bool sim_call = relax_in_call_;
            int sim_matched = relax_close_matched_;
            auto sim_step = [&](int32_t tok) {
                if (relax_call_open_ >= 0 && tok == relax_call_open_) sim_call = true;
                else if (relax_call_close_ >= 0 && tok == relax_call_close_) sim_call = false;
                if (sim_think) {
                    bool hit = relax_think_close_ >= 0 && tok == relax_think_close_;
                    if (!hit && relax_close_seq_n_ > 0) {
                        if (tok == relax_close_seq_[sim_matched]) {
                            if (++sim_matched == relax_close_seq_n_) hit = true;
                        } else {
                            sim_matched = tok == relax_close_seq_[0] ? 1 : 0;
                        }
                    }
                    if (hit) { sim_think = false; sim_matched = 0; }
                } else if (relax_think_open_ >= 0 && tok == relax_think_open_) {
                    sim_think = true; sim_matched = 0;
                }
            };
            auto sim_closes = [&](int32_t tok) {
                if (!sim_think) return false;
                if (relax_think_close_ >= 0 && tok == relax_think_close_) return true;
                return relax_close_seq_n_ > 0 && tok == relax_close_seq_[sim_matched] &&
                       sim_matched + 1 == relax_close_seq_n_;
            };
            for (int i = 0; i < a; ++i) sim_step(outv[(size_t) i]);
            if (!sim_think || sim_call) return a;
            int cur = a;
            for (; cur < T - 1; ++cur) {
                const int32_t d = window[(size_t) cur + 1];
                const int32_t pick = outv[(size_t) cur];
                if (d == pick) { sim_step(pick); continue; }
                if (!sim_think || sim_call) break;
                if (relax_token_is_special(d) || sim_closes(d)) break;
                if (relax_token_is_special(pick) || sim_closes(pick)) break;
                const float* row = lp.data() + (size_t) (cur - a) * (size_t) S;
                int32_t top1_id = -1, top2_id = -1;
                std::memcpy(&top1_id, &row[2], sizeof(int32_t));
                std::memcpy(&top2_id, &row[4], sizeof(int32_t));
                const float top1_lp = row[3];
                const float top2_lp = row[5];
                if (top1_id != pick || d != top2_id || top2_id < 0) break;
                if (!std::isfinite(top1_lp) || !std::isfinite(top2_lp) || (top1_lp - top2_lp) > req_relax) break;
                outv[(size_t) cur] = d;
                ++relaxed_kept_;
                sim_step(d);
            }
            return cur;
        }
    }
    void relax_observe_emitted(int e0, int last_emit) {
        if (!relax_on_) return;
        for (int i = e0; i <= last_emit && (size_t) i < outv.size(); ++i)
            relax_step_token(outv[(size_t) i]);
    }
    int tree_acc_ = -1;
    bool grammar_mutated_ = false;
    bool resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e);
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold);
    void note_draft_probs(bool from_sfx, int n_neural);
    void stamp_before_commit() {}
    bool commit(int keep, std::string& e, int phase);
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, bool series, bool grammar_window, bool will_draft, bool seed_slot, After& after_launch) {
        n_draft_ = 0;
        n_draft_neural_ = 0;
        hybrid_drafts_ = false;
        rt_.clear_solo_copy();
        drafter_before_ = drafter_after_;
        drafter_after_ = false;
        if (max_window() < 2 || ppl != nullptr) return true;
        if (!will_draft && !(seed_slot && rt_.session().draft_on_admission())) return true;
        if (!rt_.policy->draft_next()) return true;   // drafting does not pay now: a plain round
        const int neural = max_window();
        const int lookup_max = std::max(max_lookup_window(), rt_.session().solo_copy_window());
        const bool greedy = req_sp.greedy || req_temperature <= 0.0f;
        const bool det_draft = !req_sp.draw_drafts || greedy;
        const int64_t emitted_now = a >= e0 ? (int64_t) (a - e0 + 1) : 0;
        const int64_t next_pos = p + a + 1;
        const int next_limit = rt_.session().window_limit(next_pos);
        const int64_t next_avail = std::min<int64_t>({
            max_new - produced_n - emitted_now,
            runtime_.o.max_context - next_pos,
            next_limit > 0 ? (int64_t) next_limit : INT64_MAX});
        const bool wide_ok = will_draft && !grammar_window && req_sp.greedy && lookup_max > neural && next_limit == 0;
        const int width = wide_ok ? basalt::spec::SuffixDrafter::copy_tile(next_avail, lookup_max) : 0;
        if (rt_.sfx && a >= e0 && width > neural) {
            if ((size_t) width > sbuf_.size()) sbuf_.resize((size_t) width);
            const size_t hist_before = rt_.sfx->size();
            const int edit_rows = rt_.sfx->resume_edit(width, sbuf_.data(), outv.data() + e0, (size_t) emitted_now);
            if (edit_rows > neural) {
                after_launch();
                if (rt_.sfx->size() == hist_before + (size_t) emitted_now)
                    rt_.stage_solo_copy(&*rt_.sfx, sbuf_.data(), edit_rows - 1);
                return true;
            }
        }
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        // (the token test is the window's own room up to the drafter's fill cap: a lookup proposal never holds more
        // than max_window() - 1 tokens, so a window of 8 skips on the 7 it can carry; above that the cap decides)
        if (rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            size_t source = 0;
            const int ask = std::max(width, neural) - 1;
            if ((size_t) (ask + 1) > sbuf_.size()) sbuf_.resize((size_t) (ask + 1));
            const size_t hist_before = rt_.sfx->size();
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) emitted_now, ask, sbuf_.data(), &pre_match, &source);
            const int quote = width > neural
                ? basalt::spec::SuffixDrafter::quote_rows(pre_match, (size_t) this->n, source, std::min(width, pre_k + 1)) : 0;
            if (quote > neural) {
                after_launch();
                if (rt_.sfx->size() == hist_before + (size_t) emitted_now) {
                    const bool edited = rt_.sfx->edit((size_t) this->n, source, quote - 1, sbuf_.data());
                    rt_.stage_solo_copy(&*rt_.sfx, sbuf_.data(), quote - 1);
                    if (!edited && draft_log_ != nullptr) {
                        std::fprintf(draft_log_, "K %d %d %d\n", pre_match, quote - 1, quote);
                    }
                }
                return true;
            }
            if (rt_.sfx->replaces_launch(pre_match, pre_k, neural,
                                         rt_.policy->lookup_rate(pre_match, sampled_copies()) >= 0.90, grammar_window)) {
                if (draft_log_ != nullptr) {   // --draft-log: one line per skipped drafter launch (the K counter)
                    std::fprintf(draft_log_, "K %d %d %d\n", pre_match, pre_k, neural);
                }
                after_launch();
                return true;
            }
        }
        bool hooked = false;
        const std::function<void()> hook = [&] {
            if (!hooked) after_launch();
            hooked = true;
        };
        if (seed_slot) hook();   // emit the first token before starting the slot's drafts
        // Append the accepted tokens before looking for the next series, as the slot path already does.
        if (series && rt_.sfx && !grammar_window && e0 == 0 && a + 1 == T && rt_.session().skip_draft_for_series(T)) {
            hook();
            const int64_t pos = p + T;
            if (runtime_.series_continues(rt_.session(), *rt_.sfx, (size_t) produced_n, T, pos,
                                          std::min<int64_t>(runtime_.o.max_context - pos, max_new - produced_n), sbuf_.data()))
                return true;
        }
        const int n = drafts_ahead(T - e0, neural);   // forced prompt rows are not drafts the window used
        rt_.session().set_draft_launch_hook(&hook);
        const basalt::model::Result dr = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        rt_.session().set_draft_launch_hook(nullptr);
        drafter_after_ = dr.ok();
        if (!dr.ok()) {
            if (dr.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = dr.message;
            return false;
        }
        hook();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), neural - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        n_draft_neural_ = n_draft_;
        // Splice deterministic continuations from a full neural block: rescues weak mid-block tokens
        // and widens back into verbatim prompt text after an edit. Never splice sampled drawn drafts.
        if (rt_.sfx && wide_ok && det_draft && width > neural && neural == 8 && n_draft_ == 7) {
            if ((size_t) width > sbuf_.size()) sbuf_.resize((size_t) width);
            const int sp_rows = rt_.sfx->splice(drafts_.data(), conf_.data(), n_draft_, width, sbuf_.data());
            if (sp_rows > 0) {
                rt_.stage_solo_copy(&*rt_.sfx, sbuf_.data(), sp_rows - 1);
                return true;
            }
        }
        // Hybrid drafter -> suffix continuation: when confident drafts re-enter verbatim prompt text after an edit,
        // extend the window up to max_window() - 1 using the suffix index.
        if (rt_.sfx && det_draft && ppl == nullptr && n_draft_ >= 4 && n_draft_ < neural - 1) {
            double joint = 1.0;
            for (int i = 0; i < n_draft_; ++i) joint *= (double) conf_[(size_t) i];
            const bool sampled_req = !(req_sp.greedy || req_temperature <= 0.0f);
            const bool allow_tail = !sampled_req ||
                                    rt_.policy->window(conf_.data(), n_draft_neural_, /*causal=*/true) >=
                                        std::min(n_draft_neural_ + 1, rt_.policy->max_t());
            if (joint >= 0.60 && allow_tail) {
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) n_draft_, neural - 1 - n_draft_,
                                                       drafts_.data() + n_draft_, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match, sampled_copies());
                    for (int j = 0; j < ext; ++j) conf_[(size_t) (n_draft_ + j)] = q;
                    n_draft_ += ext;
                    hybrid_drafts_ = true;
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2);
    bool window_parts(basalt::core::WindowParts& p) const { return rt_.session().window_parts(p); }
    bool window_cold() const { return rt_.session().window_cold(); }
    void observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0);
    void mark_after_window() {}
    void mark_loop_end() {
        if (ppl == nullptr && !batch_first) rt_.prefault_during_decode((int64_t) consumed.size(), rt_.active_slot());
    }
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {
        detail::set_sampler_relax_p(req_sp, 0.0f);
        if (draft_log_ != nullptr) std::fflush(draft_log_);   // the lines of this request reach the file when it ends
    }

private:
    float default_relax() const override { return rt_.default_relax(); }
    bool relax_token_is_special(int32_t tok) const {
        if (tok < 0) return true;
        if (runtime_.text_tokenizer.loaded() && (size_t) tok < runtime_.text_tokenizer.vocab_size() &&
            runtime_.text_tokenizer.is_special(tok))
            return true;
        if (tok == relax_think_open_ || tok == relax_think_close_ || tok == relax_call_open_ || tok == relax_call_close_)
            return true;
        if (relax_special_from_ > 0 && tok >= relax_special_from_) return true;
        const auto& eos = runtime_.o.eos_ids;
        return std::find(eos.begin(), eos.end(), (int64_t) tok) != eos.end();
    }
    void relax_step_token(int32_t tok) {
        if (relax_call_open_ >= 0 && tok == relax_call_open_) relax_in_call_ = true;
        else if (relax_call_close_ >= 0 && tok == relax_call_close_) relax_in_call_ = false;
        if (relax_thinking_) {
            bool hit = relax_think_close_ >= 0 && tok == relax_think_close_;
            if (!hit && relax_close_seq_n_ > 0) {
                if (tok == relax_close_seq_[relax_close_matched_]) {
                    if (++relax_close_matched_ == relax_close_seq_n_) hit = true;
                } else {
                    relax_close_matched_ = tok == relax_close_seq_[0] ? 1 : 0;
                }
            }
            if (hit) {
                relax_thinking_ = false;
                relax_close_matched_ = 0;
            }
        } else if (relax_think_open_ >= 0 && tok == relax_think_open_ &&
                   (relax_think_close_ >= 0 || relax_close_seq_n_ > 0)) {
            relax_thinking_ = true;
            relax_close_matched_ = 0;
        }
    }
    Flow prepare_image() override;
    void shift_media(int64_t delta) override {
        for (Block& b : blocks_) b.at += delta;
    }
    int64_t held_tokens(int* source = nullptr);
    std::string rows_needed(int64_t from) const;
    Flow admit_room() override;
    Flow decode() override;
    Flow complete_begin() override;
    Flow make_room() override;
    bool release_room() override;
    void set_adapter(uint64_t id) override { rt_.session().set_adapter(id); }
    bool capture_neutral_snap(int64_t to, ConvCheckpoint& out) override;
    bool checkpoint_mount(const ConvCheckpoint& c) override;
    Flow set_sampling() override;
    Flow read_to(int64_t to) override;
    Flow read_windows(int64_t to, int fw);
    basalt::model::Result read_beside(basalt::model::PrefillRequest& pr, bool& failed);
    bool yield_admission();
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    void slot_init(BSlot& sl) override;
    bool disk_kv_in_files(bool whole) const override { return !whole && rt_.session().streams_cells(); }
    Flow load_disk(const basalt::core::ConversationStore::Match& m, uint64_t bytes, bool in_files,
                   basalt::core::SavedConversation& out, std::string& error, bool& ok) override;
    Flow restore_image() override;
    void retain_image() override;
    void drop_stale_reuse() override { rt_.conversations->drop_reuse_unless(&rt_.session()); }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override {
        auto sp = req_sp;
        detail::set_sampler_relax_p(sp, 0.0f);   // relaxed drafting is solo-only
        rt_.set_slot_sampling(slot, sp);
    }
    void prompt_sfx_begin() override;
    void prompt_sfx_end() override;
    Flow prompt_end() override;
    bool turn_checkpoint_at_last_token() const override { return true; }
    int64_t prompt_checkpoint_rows() const override { return rt_.check_pool > 0 ? rt_.session().prompt_checkpoint_rows() : 0; }
    DoneCounts done_counts() override;
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }
    void progress_line(const char* tag, int64_t at_pos);

    basalt::core::DecodeHostTiming host_timing_{};
    basalt::core::DecodeHostTiming::AdaptStats adapt0_{};
    int64_t timing_rows_{};
    double timing_verify_{}, timing_commit_{}, timing_commit_draft_emit_{};
    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    int forced_ = 0;   // the window's forced prompt rows before its emitted row
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    bool drafter_before_ = false, drafter_after_ = false;   // the drafter ran before this round's window, after it
    std::vector<int32_t> drafts_, sbuf_;
    basalt::spec::WideCopy wide_copy_;   // how wide the request's copies go while it samples or a grammar holds it
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    int n_draft_neural_ = 0;
    FILE* draft_log_ = nullptr;
    basalt::model::ModelSession::ExpertCounts counts0_;
    basalt::model::Result round_;   // the round TierStep ran before the window
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
    SfxSyncTask sfx_sync_{};
    bool relax_on_ = false;
    bool relax_thinking_ = false;
    bool relax_in_call_ = false;
    int32_t relax_think_open_ = -1;
    int32_t relax_think_close_ = -1;
    int32_t relax_close_seq_[4] = {-1, -1, -1, -1};
    int relax_close_seq_n_ = 0;
    int relax_close_matched_ = 0;
    int32_t relax_call_open_ = -1;
    int32_t relax_call_close_ = -1;
    int32_t relax_special_from_ = 0;
    int64_t relaxed_kept_ = 0;
};

}  // namespace basalt::program::serve

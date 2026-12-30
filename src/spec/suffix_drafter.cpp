// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int fill_cap)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)), fill_cap_(std::max(1, fill_cap)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    edited_.clear();
    edit_start_ = 0;
    hist_.clear();
    older_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    cursor_next_ = 0;
    copy_distance_ = 0;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    edited_.clear();
    edit_start_ = 0;
    if (!extend) reset();
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_next_ = 0;
    copy_distance_ = 0;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    // Keep an ordinary extension cheap. Below capacity, equal histories retain the same positions regardless of table size.
    if ((!extend || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        fill_cap_ == prepared->fill_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        *this = *prepared;
        edited_.clear();
        edit_start_ = 0;
        last_match_ = 0;
        // The copy brings prepared's cursor along, and this drafter's own names the history it is leaving: admission
        // hands out a fresh index with no cursor, and the caller's next propose() searches one out - an append only
        // advances a cursor a search established, it never establishes one.
        cursor_next_ = 0;
        copy_distance_ = 0;
        return true;
    }
    sync_prefix(tokens, n, extend);
    append(pick);
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // The appended token is the source's next token while the generation follows it; one token off and the
        // cursor no longer names a source, so it goes. Compared before push_back: at a lag of one the cursor sits
        // on the token just pushed, not on the source position it left.
        if (cursor_next_ != 0) {
            if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tokens[i]) ++cursor_next_;
            else cursor_next_ = 0;
        }
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    if (s->latest) {
        if (!s->older) {
            older_.emplace_back();
            s->older = (uint32_t) older_.size();
        }
        auto& prev = older_[s->older - 1].pos;
        for (int w = WAYS - 2; w > 0; --w) prev[w] = prev[w - 1];
        prev[0] = s->latest;
    }
    s->latest = (uint32_t) end;
}

// A repeated field name can evict the quoted occurrence from both bounded tables.
// Recheck its position against actual tokens, including any pending output, before taking it.
int SuffixDrafter::continued_match(const int32_t* extra, size_t extra_n, size_t& end) const {
    const size_t n = hist_.size() + extra_n;
    if (copy_distance_ < (size_t) LONG_ORDER || copy_distance_ >= n) return 0;
    const size_t p = n - 1 - copy_distance_;
    const auto at = [&](size_t i) { return i < hist_.size() ? hist_[i] : extra[i - hist_.size()]; };
    int len = 0;
    while (len < max_match_ && (size_t) len <= p && at(p - (size_t) len) == at(n - 1 - (size_t) len)) ++len;
    if (len < 2 * LONG_ORDER) return 0;
    end = p;
    return len;
}

// A short period can end at the anchor. Only extrapolate after at least two full matching
// periods and a long exact run. All extrapolated tokens remain target-verified drafts.
static int finish_period(int32_t* out, int n, int limit, int match) {
    if (limit <= 8 || n <= 0 || match < 6 * SuffixDrafter::LONG_ORDER || n > match / 2) return n;
    for (int i = n; i < limit; ++i) out[i] = out[i - n];
    return limit;
}

int SuffixDrafter::propose(int max_k, int32_t* out, size_t* source) {
    if (source) *source = 0;
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    // Read on from the position the last proposal used while the history still reproduces it: no search, and no
    // chance of answering with another occurrence of the same suffix. The source has to still clear min_match_,
    // the same bar the search has: below it the cursor is dropped and the search below decides. propose() does not
    // move the cursor here - serve calls it twice in a round (a launch-skip check, then the draft itself) with no
    // append() between, and a cursor that moved would hand the second call a proposal shifted by the first one's length.
    if (cursor_next_ != 0 && cursor_next_ <= cur) {
        int len = 0;
        while (len < max_match_ && cursor_next_ > (size_t) len &&
               hist_[cursor_next_ - 1 - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) {
            last_match_ = len;
            if (source) *source = cursor_next_;
            copy_distance_ = len >= 2 * LONG_ORDER ? cur - (cursor_next_ - 1) : 0;
            int k = 0;
            for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            return finish_period(out, k, max_k, len);
        }
        cursor_next_ = 0;
    }
    // The trigram slot holds only the newest repeats of a common trigram; the long slot keeps the repeats of the last
    // LONG_ORDER tokens, so an older source of a quoted stretch survives there. Longest match wins, the long slot's first.
    const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                            find_slot(table_, key_at(cur), false)};
    size_t best_end = 0;
    int best_len = continued_match(nullptr, 0, best_end);
    copy_distance_ = 0;
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
        for (int w = 0; w < (prev ? WAYS : 1); ++w) {
            const size_t p = w ? prev[w - 1] : s->latest;
            if (!p) break;
            if (p >= cur) continue;                         // the current suffix itself
            int len = 0;
            while (len < max_match_ && (size_t) len <= p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    if (best_len < min_match_) {
        cursor_next_ = 0;
        return 0;
    }
    last_match_ = best_len;
    if (source) *source = best_end + 1;
    if (best_len >= 2 * LONG_ORDER) copy_distance_ = cur - best_end;
    // The next round reads on from where this proposal starts: append() hands back hist_[best_end + 1] first, so
    // the cursor advances one token per accepted one while the history reproduces the source.
    cursor_next_ = best_end + 1;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return finish_period(out, k, max_k, best_len);
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out,
                                 size_t* source) const {
    if (source) *source = 0;
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    // A live cursor predicts the continuation of the source it locked onto. Run the same advance append() does -
    // the source may run on into the hypothetical tokens themselves, exactly as it may into the accepted ones -
    // and report the match the next propose() re-verifies backwards at its tail, so a launch-skip check and the
    // draft it stands for cannot report different matches. The bar is the search's own: below min_match_ the
    // cursor is dropped and the search decides, exactly as it does after a real append.
    if (cursor_next_ != 0) {
        size_t pos = cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < base_n + i && at(pos) == extra[i]) ++pos;
            else { live = false; break; }
        }
        if (live && pos <= cur) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len &&
                   at(pos - 1 - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_) {
                if (match_out) *match_out = len;
                if (source) *source = pos;
                int k = 0;
                for (size_t q = pos; q <= cur && k < max_k; ++q) out[k++] = at(q);
                return finish_period(out, k, max_k, len);
            }
        }
    }
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                            find_slot_ro(table_, tri_key)};
    // A pending block can displace a source from either bounded bucket. Replay just
    // those two buckets locally, including the final anchor, so a splice or lookahead sees
    // the same recent sources as a real append without mutating the index.
    uint32_t cand[2][WAYS] = {};
    int cand_n[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        const size_t order = i == 0 ? (size_t) LONG_ORDER : size_t{3};
        if (tot < order) continue;
        const Slot* s = slots[i];
        if (s != nullptr && s->latest) {
            cand[i][cand_n[i]++] = s->latest;
            if (s->older) {
                const uint32_t* prev = older_[s->older - 1].pos;
                for (int w = 0; w < WAYS - 1 && prev[w]; ++w) cand[i][cand_n[i]++] = prev[w];
            }
        }
        if (extra_n != 0) {
            for (size_t p = std::max(base_n, order - 1); p <= cur; ++p) {
                size_t j = 0;
                while (j < order && at(p - j) == at(cur - j)) ++j;
                if (j == order) {
                    const int shift = std::min(cand_n[i], WAYS - 1);
                    for (int w = shift; w > 0; --w) cand[i][w] = cand[i][w - 1];
                    cand[i][0] = (uint32_t) p;
                    if (cand_n[i] < WAYS) ++cand_n[i];
                }
            }
        }
    }
    size_t best_end = 0;
    int best_len = continued_match(extra, extra_n, best_end);
    for (int i = 0; i < 2; ++i) {
        for (int w = 0; w < cand_n[i]; ++w) {
            const size_t p = cand[i][w];
            if (!p || p >= cur) continue;
            int len = 0;
            while (len < max_match_ && (size_t) len <= p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    if (best_len < min_match_) return 0;
    if (match_out) *match_out = best_len;
    if (source) *source = best_end + 1;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return finish_period(out, k, max_k, best_len);
}

int SuffixDrafter::quote_rows(int match, size_t prompt, size_t source, int room) {
    if (match < 12 || source < (size_t) match || source >= prompt) return 0;
    for (int rows : {64, 32, 16}) {
        if (room >= rows && prompt - source >= (size_t) (rows - 1) && match >= 8 + rows / 4) return rows;
    }
    return 0;
}

bool SuffixDrafter::edit(size_t prompt, size_t source, int n, int32_t* out) {
    // Match two short edits backwards, each with an identical run on both sides.
    // Restrict the search to the current request and a bounded tail of its reply.
    edited_.clear();
    edit_start_ = 0;
    if (n <= 0 || n > 63 || source >= prompt || prompt >= hist_.size() ||
        (size_t) n > prompt - source) return false;
    constexpr size_t anchor = 6, limit = 8;
    size_t a = source, b = hist_.size();
    const size_t floor = std::max(prompt, b > 2048 ? b - 2048 : size_t{0});
    const auto equal = [&](size_t x, size_t y, size_t count) {
        return std::equal(hist_.data() + x, hist_.data() + x + count, hist_.data() + y);
    };
    size_t before = 0, after = 0, from = 0, to = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const size_t end = b;
        while (a && b > floor && hist_[a - 1] == hist_[b - 1]) { --a; --b; }
        if (end - b < anchor || a < anchor + 1 || b - floor < anchor + 1) return false;
        if (pass == 1) {
            if (a < before + anchor || b - floor < after + anchor || !equal(a - before, from, before) ||
                !equal(b - after, to, after) || !equal(a - before - anchor, b - after - anchor, anchor)) return false;
            break;
        }
        // First agreement with the shortest combined difference. Empty spans are excluded.
        for (size_t total = 2; total <= 2 * limit && !before; ++total) {
            for (size_t x = 1; x < total && x <= limit; ++x) {
                const size_t y = total - x;
                if (y > limit || a < x + anchor || b - floor < y + anchor) continue;
                if (!equal(a - x - anchor, b - y - anchor, anchor)) continue;
                before = x; after = y;
                a -= x; b -= y;
                from = a; to = b;
                break;
            }
        }
        if (!before) return false;
    }
    // A later occurrence left intact by the target contradicts a blanket replacement.
    for (size_t i = from + before; i + before <= source; ++i)
        if (equal(i, from, before)) return false;
    constexpr size_t limit_out = 1024;
    edit_start_ = hist_.size();
    bool changed = false;
    for (size_t i = source; i < prompt && edited_.size() < limit_out;) {
        if (before <= prompt - i && equal(i, from, before)) {
            for (size_t j = 0; j < after && edited_.size() < limit_out; ++j) edited_.push_back(hist_[to + j]);
            i += before;
            changed = true;
        } else edited_.push_back(hist_[i++]);
    }
    if (!changed || edited_.size() < (size_t) n) {
        edited_.clear();
        edit_start_ = 0;
        return false;
    }
    std::copy_n(edited_.data(), n, out);
    return true;
}

int SuffixDrafter::resume_edit(int room, int32_t* out, const int32_t* extra, size_t count) const {
    if (room < 16 || edited_.empty() || hist_.size() < edit_start_) return 0;
    const size_t used = hist_.size() - edit_start_;
    if (used > edited_.size() || count > edited_.size() - used || used + count == 0) return 0;
    if (used && !std::equal(edited_.data(), edited_.data() + used, hist_.data() + edit_start_)) return 0;
    if (count && (!extra || !std::equal(extra, extra + count, edited_.data() + used))) return 0;
    for (int rows : {64, 32, 16})
        if (room >= rows && edited_.size() - used - count >= (size_t) (rows - 1)) {
            std::copy_n(edited_.data() + used + count, rows - 1, out);
            return rows;
        }
    return 0;
}

int SuffixDrafter::splice(const int32_t* block, const float* confidence, int n, int room, int32_t* out) const {
    if (n != 7 || room < 4 || confidence[0] > 1.0f) return 0;
    double joint = 1.0;
    for (int i = 1; i < n && i + 2 < room; ++i) {
        joint *= confidence[i - 1];
        if (joint < 0.72) break;
        // Let a confident block stand. Try a symbol/name continuation just before a weak
        // token, and a long copy at the end of a strong prefix after editing a line.
        if (confidence[i] >= 0.65f && i < n - 1) continue;
        int match = 0;
        const int k = propose_after(block, (size_t) i, room - 1 - i, out + i, &match);
        if (k < 2) continue;
        int rows = 0;
        if (match >= 3 * LONG_ORDER) {
            for (int w : {64, 32, 16})
                if (i + k + 1 >= w) { rows = w; break; }
        }
        if (!rows && match >= 6 && match > i + 2 && confidence[i] < 0.55f && out[i] != block[i])
            rows = std::min(i + k + 1, match >= LONG_ORDER ? 8 : i + 3);
        if (!rows) continue;
        std::copy_n(block, i, out);
        return rows;
    }
    return 0;
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps, follow a stable second difference after five periods, or follow a list in the prompt.
// Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    constexpr int max_stride = 256;   // bound the search independently of context length
    constexpr int max_cycle = 8;
    const int n = (int) std::min({generated, hist_.size(), (size_t) max_stride * 2 * max_cycle});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* end = hist_.data() + hist_.size();
    if (bytes(end[-1]).empty()) return 0;
    auto number = [](std::string_view s, uint32_t& value) {
        if (s.empty() || s.front() < '0' || s.front() > '9' || (s.size() > 1 && s.front() == '0')) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    // Scan the prompt tail at most once per window. Control tokens separate lists.
    auto following = [&](const int32_t* col, int stride) -> int32_t {
        const size_t stop = hist_.size() - generated;
        int32_t x = -1, y = -1, z = -1, next = -1;
        for (size_t i = stop - std::min<size_t>(stop, 2048); i < stop; ++i) {
            const int32_t id = hist_[i];
            const auto s = bytes(id);
            if (s.empty()) { x = y = z = -1; continue; }
            uint32_t value;
            if (!number(s, value)) continue;
            if (x == col[-2 * stride] && y == col[-stride] && z == col[0]) {
                if (next >= 0 && next != id) return -1;
                next = id;
            }
            x = y;
            y = z;
            z = id;
        }
        return next;
    };
    // Some tokenizers split every decimal digit. Advance a fixed-width counter
    // as one number so a carry can change a previously constant column.
    auto digit = [&](int32_t token) {
        const std::string_view s = bytes(token);
        return s.size() == 1 && s[0] >= '0' && s[0] <= '9' ? s[0] - '0' : -1;
    };
    for (int stride = 2; stride <= std::min(n / 3, max_stride); ++stride) {
        int changes = 0;
        for (int i = 1; i <= stride; ++i) {
            if (end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride]) continue;
            if (++changes > stride / 2) break;
        }
        if (changes > stride / 2) continue;
        // A new field can shift the entire layout by a token. A run of mismatches at
        // the tail invalidates that stride even while the older blocks still agree.
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) continue;
        // A changing increment (quadratic series) requires the same non-digit layout over at least five periods.
        int layout5 = -1;
        auto five_period_layout = [&]() -> bool {
            if (layout5 >= 0) return layout5 != 0;
            if (5 * stride > n) { layout5 = 0; return false; }
            for (int i = 1; i <= stride; ++i) {
                const int32_t t = end[-i];
                if (t != end[-i - stride] || t != end[-i - 2 * stride]) continue;
                if (t == end[-i - 3 * stride] && t == end[-i - 4 * stride]) continue;
                if (digit(t) >= 0 && digit(end[-i - 3 * stride]) >= 0 && digit(end[-i - 4 * stride]) >= 0) continue;
                layout5 = 0;
                return false;
            }
            layout5 = 1;
            return true;
        };
        auto digit_run = [&](const int32_t* col, int k) {
            if (digit(*col) < 0) return 0;
            const int32_t* first = col;
            const int32_t* last = col + 1;
            while (first - (end - n) > 2 * stride && digit(first[-1]) >= 0) --first;
            while (last < end && digit(*last) >= 0) ++last;
            const int width = (int) (last - first);
            if (width < 2 || width > 9 || last == end || first - (end - n) <= 2 * stride) return 0;
            int value[5] = {};
            bool padded = false;
            auto parse_row = [&](int row) -> bool {
                const int32_t* r = first - row * stride;
                if (digit(r[-1]) >= 0 || digit(r[width]) >= 0) return false;
                int v = 0;
                for (int i = 0; i < width; ++i) {
                    const int d = digit(r[i]);
                    if (d < 0) return false;
                    if (i == 0 && d == 0) padded = true;
                    v = 10 * v + d;
                }
                value[row] = v;
                return true;
            };
            for (int row = 0; row < 3; ++row)
                if (!parse_row(row)) return 0;
            const int64_t step = (int64_t) value[0] - (int64_t) value[1];
            const int64_t diff2 = step - ((int64_t) value[1] - (int64_t) value[2]);
            if (diff2 != 0) {
                if (!five_period_layout() || first - (end - n) <= 4 * stride) return 0;
                if (!parse_row(3) || !parse_row(4)) return 0;
                if ((int64_t) value[1] - 2LL * (int64_t) value[2] + (int64_t) value[3] != diff2) return 0;
                if ((int64_t) value[2] - 2LL * (int64_t) value[3] + (int64_t) value[4] != diff2) return 0;
            }
            const int64_t ahead = 1 + k / stride;
            const int64_t next = (int64_t) value[0] + step * ahead + diff2 * (ahead * (ahead + 1) / 2);
            if (next < 0 || next > 999999999) return 0;
            char digits[9];
            const auto r = std::to_chars(digits, digits + sizeof digits, next);
            const int len = (int) (r.ptr - digits);
            if (len > width || (!padded && len != width)) return 0;
            char buf[9];
            const int pad = width - len;
            for (int i = 0; i < pad; ++i) buf[i] = '0';
            std::memcpy(buf + pad, digits, (size_t) len);
            const int off = (int) (col - first);
            if (k == 0) {
                for (int i = 0; i < off; ++i)
                    if (digit(first[stride + i]) != buf[i] - '0') return 0;
            }
            const int count = std::min(cap - k, (int) (last - col));
            for (int i = 0; i < count; ++i) {
                const int32_t id = piece({buf + off + i, 1});
                if (id < 0) return 0;
                out[k + i] = id;
            }
            return count;
        };
        int k = 0;
        for (; k < cap; ++k) {
            const int32_t* col = end - stride + k % stride;
            int32_t id = -1;
            const int digits = digit_run(col, k);
            if (digits > 0) {
                k += digits - 1;
                continue;
            }
            // Require two full repetitions of a cycle (three observations for a constant; add a wrap past cycle 4).
            for (int cycle = 1; cycle <= max_cycle; ++cycle) {
                const int count = cycle <= 4 ? std::max(3, 2 * cycle) : 2 * cycle + 1;
                if (count * stride > n) break;
                int j = cycle;
                while (j < count && col[-j * stride] == col[(cycle - j) * stride]) ++j;
                if (j == count) {
                    id = col[(k / stride % cycle + 1 - cycle) * stride];
                    break;
                }
            }
            if (id < 0) {
                uint32_t a, b, c;
                if (!number(bytes(col[0]), a) || !number(bytes(col[-stride]), b) || !number(bytes(col[-2 * stride]), c)) break;
                const int64_t step = (int64_t) a - (int64_t) b;
                const int64_t diff2 = step - ((int64_t) b - (int64_t) c);
                if (diff2 != 0) {
                    uint32_t d, e;
                    if (five_period_layout() && col - (end - n) >= 4 * stride &&
                        number(bytes(col[-3 * stride]), d) && number(bytes(col[-4 * stride]), e) &&
                        (int64_t) b - 2LL * (int64_t) c + (int64_t) d == diff2 &&
                        (int64_t) c - 2LL * (int64_t) d + (int64_t) e == diff2) {
                        const int64_t ahead = 1 + k / stride;
                        const int64_t next = (int64_t) a + step * ahead + diff2 * (ahead * (ahead + 1) / 2);
                        if (next < 0 || next > UINT32_MAX) break;
                        char digits[10];
                        const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                        id = piece({digits, (size_t) (r.ptr - digits)});
                    } else {
                        if (!prompt_numbers || generated >= hist_.size() || k >= stride ||
                            stride < LONG_ORDER || stride - changes < 6) break;
                        prompt_numbers = false;
                        id = following(col, stride);
                    }
                } else {
                    const int64_t next = (int64_t) a + step * (1 + k / stride);
                    if (next < 0 || next > UINT32_MAX) break;
                    char digits[10];
                    const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                    id = piece({digits, (size_t) (r.ptr - digits)});
                }
            }
            if (id < 0 || bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= LONG_ORDER) return k;
    }
    return 0;
}

}  // namespace basalt::spec

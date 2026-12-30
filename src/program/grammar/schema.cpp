// src/program/grammar/schema.cpp - see schema.hpp. The JSON-schema conversion is a port of llama.cpp's
// json-schema-to-grammar (schema_convert.cpp, json_schema.cpp); this file dispatches requests to the answer and tool-call grammars.
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/reply_form.hpp"

#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>

#include "schema_internal.hpp"

namespace basalt::program::grammar {

std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err, const std::string& header) {
    JsonValue schema;
    if (!JsonReader::parse(schema_json, schema, err)) return "";
    try {
        const SchemaDocument doc = build_schema_document(schema);
        if (header.empty()) return schema_document_to_gbnf(doc);
        SchemaConverter c;
        c.add_rule("root", gbnf_format_literal(header) + " " + c.add_schema("answer", *doc.root));
        c.check_errors();
        return c.format_grammar();
    } catch (const std::invalid_argument& e) {
        err = std::string("schema: ") + e.what();
    } catch (const std::runtime_error& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
    }
    return "";
}

namespace {

using Type = JsonValue::Type;

void collect_names(const JsonValue& tools, std::vector<std::string>& names) {
    for (const JsonValue& t : tools.items) {
        const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
        const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
        if (nm && nm->is(Type::String)) names.push_back(nm->s);
    }
}

/// "parallel": false (parallel_tool_calls: false) limits a reply to one call
bool parallel_calls(const JsonValue& req) {
    const JsonValue* p = req.get("parallel");
    return !(p && p->is(Type::Bool) && !p->b);
}

bool tool_form_equal(const ToolForm& a, const ToolForm& b) {
    return a.call_open == b.call_open && a.call_close == b.call_close &&
           a.fn_open == b.fn_open && a.fn_mid == b.fn_mid && a.fn_close == b.fn_close &&
           a.fn_close_empty == b.fn_close_empty &&
           a.param_open == b.param_open && a.param_mid_text == b.param_mid_text &&
           a.param_mid_value == b.param_mid_value && a.param_close == b.param_close &&
           a.param_close_text == b.param_close_text && a.param_sep == b.param_sep &&
           a.text_end == b.text_end && a.text_never == b.text_never &&
           a.call_join == b.call_join && a.call_join_end == b.call_join_end &&
           a.call_head == b.call_head && a.call_start == b.call_start && a.call_note == b.call_note &&
           a.calls_share_block == b.calls_share_block && a.trigger == b.trigger &&
           a.trigger_pattern == b.trigger_pattern && a.json_args == b.json_args &&
           a.sorted_args == b.sorted_args;
}

struct CachedGrammarEntry {
    size_t hash = 0;
    std::string json;
    ToolForm tform;
    std::string answer_header;
    RequestGrammar result;
};

struct RequestGrammarCache {
    static constexpr size_t kMaxEntries = 32;
    static constexpr size_t kMaxJsonBytes = 4u << 20;
    std::mutex mu;
    std::list<CachedGrammarEntry> lru;
};

RequestGrammarCache& request_grammar_cache() {
    static RequestGrammarCache cache;
    return cache;
}

RequestGrammar compile_grammar_from_request(const std::string& grammar_json, std::string& err) {
    err.clear();
    RequestGrammar out;
    JsonValue req;
    if (!JsonReader::parse(grammar_json, req, err)) return out;
    const JsonValue* kind = req.is(Type::Object) ? req.get("kind") : nullptr;
    if (!kind || !kind->is(Type::String)) {
        err = "grammar: missing kind";
        return out;
    }
    if (const JsonValue* think = req.get("think"); think && think->is(Type::Bool)) out.think = think->b;
    std::string gbnf;
    if (kind->s == "text") {   // no grammar
        if (const JsonValue* calls = req.get("calls"); calls && calls->is(Type::Bool)) out.calls = calls->b;
        return out;
    }
    if (kind->s == "json_object" || kind->s == "json_schema") {
        std::string schema = R"({"type":"object"})";
        if (kind->s == "json_schema") {
            const JsonValue* sch = req.get("schema");
            if (!sch) {
                err = "grammar: json_schema needs a schema";
                return out;
            }
            schema = sch->dump();
        }
        if (const JsonValue* tools = req.get("tools")) {   // tool calls or the JSON answer, from the first answer token
            if (!tools->is(Type::Array)) {
                err = "grammar: tools needs an array";
                return out;
            }
            collect_names(*tools, out.call_names);
            ToolGrammarOptions opt;
            opt.answer_schema = schema;
            opt.multiple_calls = parallel_calls(req);
            opt.take_head = !tool_form().call_start.empty();
            gbnf = tool_call_gbnf(tools->dump(), opt, err);
        } else {
            gbnf = json_schema_to_gbnf(schema, err, reply_form().answer_header);
        }
        if (const std::string& header = reply_form().answer_header; !header.empty()) {   // the grammar starts at the answer's header or a call
            out.triggers.words = {header};
            if (!out.call_names.empty()) {
                if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
                else out.triggers.words.push_back(tool_form().trigger);
            }
            out.triggers.once = true;
        }
    } else if (kind->s == "gbnf") {
        // a grammar written out: the raw-completion API's request field, held from the first generated token
        const JsonValue* text = req.get("bnf");
        if (!text || !text->is(Type::String)) {
            err = "grammar: gbnf needs a string";
            return out;
        }
        out.grammar = Grammar::parse(text->s, err);
        return out;
    } else if (kind->s == "tools") {
        const JsonValue* tools = req.get("tools");
        if (!tools || !tools->is(Type::Array)) {
            err = "grammar: tools needs an array";
            return out;
        }
        std::string only;   // a named choice
        if (const JsonValue* tc = req.get("tool_choice")) {
            if (tc->is(Type::String) && tc->s == "none") return out;
            if (tc->is(Type::String) && tc->s == "required") out.must_call = true;
            if (tc->is(Type::Object)) {
                const JsonValue* ty = tc->get("type");
                if (ty && ty->is(Type::String)) {
                    if (ty->s == "none") return out;
                    if (ty->s == "any" || ty->s == "required") out.must_call = true;
                }
                const JsonValue* fn = tc->get("function");
                const JsonValue* nm = fn && fn->is(Type::Object) ? fn->get("name") : tc->get("name");
                if (nm && nm->is(Type::String) && !nm->s.empty()) {
                    only = nm->s;
                    out.must_call = true;
                }
            }
        }
        JsonValue list = *tools;
        if (!only.empty()) {
            list.items.clear();
            for (const JsonValue& t : tools->items) {
                const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
                const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
                if (nm && nm->is(Type::String) && nm->s == only) list.items.push_back(t);
            }
        }
        collect_names(list, out.call_names);
        ToolGrammarOptions opt;
        opt.multiple_calls = parallel_calls(req);
        opt.include_head = out.must_call && !out.think && !tool_form().call_head.empty();
        opt.take_head = !tool_form().call_start.empty();
        gbnf = tool_call_gbnf(list.dump(), opt, err);
        if (!opt.include_head) {
            if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
            else out.triggers.words = {tool_form().trigger};
            out.triggers.once = !opt.multiple_calls;   // parallel_tool_calls: false: the call is the last thing before the end
        }
    } else {
        err = "grammar: unknown kind '" + kind->s + "'";
        return out;
    }
    if (gbnf.empty()) return out;
    out.grammar = Grammar::parse(gbnf, err);
    return out;
}

}  // namespace

RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err) {
    err.clear();
    const bool cacheable = grammar_json.size() <= RequestGrammarCache::kMaxJsonBytes;
    const size_t h = cacheable ? std::hash<std::string>{}(grammar_json) : 0;
    const ToolForm& tf = tool_form();
    const std::string& ah = reply_form().answer_header;
    if (cacheable) {
        RequestGrammarCache& cache = request_grammar_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        for (auto it = cache.lru.begin(); it != cache.lru.end(); ++it) {
            if (it->hash == h && it->json == grammar_json && it->answer_header == ah &&
                tool_form_equal(it->tform, tf)) {
                if (it != cache.lru.begin()) cache.lru.splice(cache.lru.begin(), cache.lru, it);
                return it->result;
            }
        }
    }
    const ToolForm tf_snap = cacheable ? tf : ToolForm{};
    const std::string ah_snap = cacheable ? ah : std::string{};
    RequestGrammar out = compile_grammar_from_request(grammar_json, err);
    if (cacheable && err.empty()) {
        RequestGrammarCache& cache = request_grammar_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        for (auto it = cache.lru.begin(); it != cache.lru.end(); ++it) {
            if (it->hash == h && it->json == grammar_json && it->answer_header == ah_snap &&
                tool_form_equal(it->tform, tf_snap)) {
                if (it != cache.lru.begin()) cache.lru.splice(cache.lru.begin(), cache.lru, it);
                return out;
            }
        }
        cache.lru.push_front({h, grammar_json, tf_snap, ah_snap, out});
        while (cache.lru.size() > RequestGrammarCache::kMaxEntries) cache.lru.pop_back();
    }
    return out;
}

}  // namespace basalt::program::grammar

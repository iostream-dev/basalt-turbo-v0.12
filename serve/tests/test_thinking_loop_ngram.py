"""Tests for the rolling non-overlapping token-ID n-gram thinking-loop breaker and Qwen4 reasoning_ban."""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY  # noqa: E402
from serve.config import build_parser  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.models.qwen4 import Qwen4  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.service_core import REASONING_CLOSE  # noqa: E402
from serve.service_think import ThinkWatch  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


def _distinct_text(n_tokens: int, seed: int = 0) -> str:
    """Deterministic plain ASCII text of exact byte length `n_tokens` with no repeated 8-grams."""
    chunks: list[str] = []
    total = 0
    i = seed
    while total < n_tokens:
        part = f"w{i:04d} "
        chunks.append(part)
        total += len(part)
        i += 1
    return "".join(chunks)[:n_tokens]


class _Qwen4Tok(ByteTokenizer):
    """ByteTokenizer extended with Qwen4's single-token control markers."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class _LoopEngine(MockEngine):
    """Emits `thought + close_tag + answer`; a prompt ending in `close_tag` answers directly."""

    def __init__(self, tok: ByteTokenizer, thought: str, answer: str = "The answer is 4.",
                 close_tag: str = "</think>\n\n", burst: bool = False):
        super().__init__(tok, "x", max_context=8192)
        self.thought = thought
        self.answer = answer
        self.close_tag = close_tag
        self.burst = burst
        self.prompts: list[list[int]] = []
        self.samplings: list[dict | None] = []
        self._local = threading.local()

    def has_buffered_token(self) -> bool:
        return bool(getattr(self._local, "more", False))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        self.samplings.append(dict(sampling) if isinstance(sampling, dict) else sampling)
        text = self.tok.decode(ids)
        if text.endswith(self.close_tag):
            seq = self.tok.encode(self.answer, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        else:
            full = self.thought + self.close_tag + self.answer
            seq = self.tok.encode(full, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        seq = seq[:max_new]
        try:
            for idx, t in enumerate(seq):
                if cancel.is_set():
                    return
                self._local.more = self.burst and (idx + 1 < len(seq))
                yield t
        finally:
            self._local.more = False
        self.last = {"finish": "stop", "reused": 0}


def _collect(svc: Service, ids: list[int], max_new: int = 2048, sampling: dict | None = None):
    reasoning: list[str] = []
    content: list[str] = []
    done = None
    for kind, val in svc.run(ids, True, [], max_new, sampling or {}, threading.Event()):
        if kind == "event":
            if val.kind == "reasoning":
                reasoning.append(val.text)
            elif val.kind == "content":
                content.append(val.text)
        elif kind == "done":
            done = val
    return "".join(reasoning), "".join(content), done


class ThinkingLoopNgramTest(unittest.TestCase):
    def _make_service(self, thought: str, answer: str = "The answer is 4.", *,
                      ngram_n: int = 8, ngram_repeats: int = 4, burst: bool = False):
        tok = ByteTokenizer()
        engine = _LoopEngine(tok, thought, answer, burst=burst)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0
        svc.thinking_loop_ngram = ngram_n
        svc.thinking_loop_ngram_repeats = ngram_repeats
        ids = svc.encode_prompt([{"role": "user", "content": "2+2?"}], None, {})
        return svc, engine, tok, ids

    def test_ngram_breaks_multitoken_phrase_loop_in_thinking(self):
        warmup = _distinct_text(130)
        phrase = "abcdefghij"  # 10 distinct tokens
        thought = warmup + phrase * 6
        svc, engine, tok, ids = self._make_service(thought)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            reasoning, content, done = _collect(svc, ids)

        self.assertEqual(len(engine.prompts), 2)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reasoning_wrap_up"], "loop")
        self.assertEqual(content, "The answer is 4.")
        # Breaks on the 8th token of the 4th non-overlapping occurrence (pos 130 + 30 + 8 = 168).
        expected_prefix = warmup + phrase * 3 + phrase[:8]
        self.assertEqual(reasoning, expected_prefix + REASONING_CLOSE.split("</think>")[0])
        self.assertEqual(
            engine.prompts[1],
            engine.prompts[0] + tok.encode(expected_prefix) + tok.encode(REASONING_CLOSE, parse_special=True),
        )
        self.assertIn(
            "[server] thinking repeated 8-token phrase 4 times within 512 tokens, ending it",
            out.getvalue(),
        )

    def test_ngram_ignores_repetitive_json_and_code_in_answer(self):
        thought = _distinct_text(160)
        row = '{"id":1234}\n'  # 12 tokens
        answer = row * 20
        svc, engine, _, ids = self._make_service(thought, answer=answer)

        reasoning, content, done = _collect(svc, ids)

        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("reasoning_wrap_up", done)
        self.assertEqual(reasoning, thought)
        self.assertEqual(content, answer)

    def test_ngram_resets_across_reasoning_exit(self):
        # 1) Direct ThinkWatch check: 3 repeats in reasoning, exit to content, 3 more in a new block never accumulate.
        watch = ThinkWatch(ngram_n=8, ngram_repeats=4, ngram_window=512, ngram_warmup=128)
        phrase_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        for t in range(1000, 1130):
            watch.token(t, True)
        for _ in range(3):
            for t in phrase_ids:
                watch.token(t, True)
        self.assertEqual(watch.ngram_reason, "")
        watch.token(999, False)
        self.assertEqual(watch._pos, 0)
        self.assertEqual(len(watch._ring), 0)
        self.assertEqual(len(watch._evict), 0)
        self.assertEqual(len(watch._hits), 0)
        self.assertEqual(watch.ngram_reason, "")
        for t in range(2000, 2130):
            watch.token(t, True)
        for _ in range(3):
            for t in phrase_ids:
                watch.token(t, True)
        self.assertEqual(watch.ngram_reason, "")

        # 2) End-to-end Service.run check: 3 repeats in thinking then 10x in content never triggers and resets state.
        phrase = "abcdefghij"
        thought = _distinct_text(130) + phrase * 3
        answer = phrase * 10
        svc, engine, _, ids = self._make_service(thought, answer=answer)
        watches: list[ThinkWatch] = []
        orig_init = ThinkWatch.__init__

        def tracked_init(self_w, *a, **kw):
            watches.append(self_w)
            return orig_init(self_w, *a, **kw)

        with mock.patch.object(ThinkWatch, "__init__", tracked_init):
            reasoning, content, done = _collect(svc, ids)

        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("reasoning_wrap_up", done)
        self.assertEqual(reasoning, thought)
        self.assertEqual(content, answer)
        self.assertEqual(len(watches), 1)
        self.assertEqual(watches[0]._pos, 0)
        self.assertEqual(watches[0]._hits, {})
        self.assertEqual(watches[0].ngram_reason, "")

    def test_ngram_window_expiry_avoids_false_positive(self):
        phrase = "abcdefgh"  # 8 tokens
        # 3 early occurrences (pos 138, 146, 154), then 520 distinct tokens (> 512 window), then 2 late occurrences.
        early = _distinct_text(130, seed=0) + phrase * 3
        gap = _distinct_text(520, seed=1000)
        late = phrase * 2
        thought = early + gap + late
        svc, engine, _, ids = self._make_service(thought)

        reasoning, content, done = _collect(svc, ids, max_new=2048)

        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("reasoning_wrap_up", done)
        self.assertEqual(reasoning, thought)
        self.assertEqual(content, "The answer is 4.")

    def test_ngram_can_be_disabled_with_zero(self):
        warmup = _distinct_text(130)
        phrase = "abcdefghij"
        thought = warmup + phrase * 6
        svc, engine, _, ids = self._make_service(thought, ngram_n=0)

        reasoning, content, done = _collect(svc, ids)

        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(done["finish"], "stop")
        self.assertNotIn("reasoning_wrap_up", done)
        self.assertEqual(reasoning, thought)
        self.assertEqual(content, "The answer is 4.")

    def test_ngram_breaks_cleanly_during_sse_burst_drain(self):
        warmup = _distinct_text(130)
        phrase = "abcdefghij"
        thought = warmup + phrase * 6
        svc, engine, _, ids = self._make_service(thought, burst=True)

        reasoning_token_calls = 0
        feeds: list[str] = []
        orig_token = ThinkWatch.token
        orig_parser = svc.dialect.parser

        def tracked_token(self_w, t, reasoning):
            nonlocal reasoning_token_calls
            if reasoning:
                reasoning_token_calls += 1
            return orig_token(self_w, t, reasoning)

        def tracked_parser(*a, **kw):
            p = orig_parser(*a, **kw)
            orig_feed = p.feed

            def feed(text, *fa, **fkw):
                feeds.append(text)
                return orig_feed(text, *fa, **fkw)

            p.feed = feed
            return p

        with mock.patch.object(ThinkWatch, "token", tracked_token), \
             mock.patch.object(svc.dialect, "parser", tracked_parser):
            reasoning, content, done = _collect(svc, ids)

        expected_prefix = warmup + phrase * 3 + phrase[:8]
        self.assertEqual(len(engine.prompts), 2)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reasoning_wrap_up"], "loop")
        self.assertEqual(reasoning, expected_prefix + REASONING_CLOSE.split("</think>")[0])
        self.assertEqual(content, "The answer is 4.")
        # Exact 1-to-1 token accounting: zero double-counting between #4470 fast path and normal path.
        self.assertEqual(reasoning_token_calls, len(expected_prefix))
        # Burst coalescing actually merged tokens rather than calling parser.feed once per token.
        self.assertLess(len(feeds), len(expected_prefix) // 3)

    def test_qwen4_bans_reopening_think_after_loop_close(self):
        dialect = Qwen4()
        self.assertEqual(dialect.reasoning_close, "</think>")
        self.assertEqual(dialect.reasoning_ban, "<think>")

        tok = _Qwen4Tok()
        think_open_id = tok.encode("<think>", parse_special=True)[0]
        warmup = _distinct_text(130)
        phrase = "abcdefghij"
        thought = warmup + phrase * 6
        engine = _LoopEngine(tok, thought, answer="Final Qwen4 answer.", close_tag="</think>")
        svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        svc.answer_room = 0
        svc.thinking_loop_ngram = 8
        svc.thinking_loop_ngram_repeats = 4
        ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {})

        reasoning, content, done = _collect(svc, ids)

        self.assertEqual(len(engine.prompts), 2)
        self.assertIsNone(((engine.samplings[0] or {}).get(BIAS_KEY) or {}).get(think_open_id))
        self.assertEqual(engine.samplings[1][BIAS_KEY][think_open_id], -100.0)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reasoning_wrap_up"], "loop")
        self.assertEqual(reasoning, warmup + phrase * 3 + phrase[:8])
        self.assertEqual(content, "Final Qwen4 answer.")

        # Safe no-op on synthetic ByteTokenizer where <think> is not a single special token.
        svc.tok = ByteTokenizer()
        self.assertEqual(svc._ban_reasoning({"temperature": 0.7}), {"temperature": 0.7})

    def test_ngram_non_overlapping_periodic_and_flag_defaults(self):
        watch = ThinkWatch(ngram_n=8, ngram_repeats=4, ngram_window=512, ngram_warmup=0)
        # Alternating 2-token pattern [1, 2]: non-overlapping 8-grams finish at positions 8, 16, 24, 32.
        for idx in range(31):
            watch.token(1 if idx % 2 == 0 else 2, True)
            self.assertEqual(watch.ngram_reason, "", f"fired prematurely at pos {idx + 1}")
        watch.token(2, True)  # pos 32 -> 4th non-overlapping occurrence of (1, 2) * 4
        self.assertEqual(watch.ngram_reason, "repeated 8-token phrase 4 times within 512 tokens")

        # ngram_repeats is clamped to >= 2.
        self.assertEqual(ThinkWatch(ngram_n=8, ngram_repeats=0).ngram_repeats, 2)
        self.assertEqual(ThinkWatch(ngram_n=8, ngram_repeats=1).ngram_repeats, 2)

        # CLI flags parse with expected defaults and explicit overrides.
        ap = build_parser()
        defaults = ap.parse_args([])
        self.assertEqual(defaults.thinking_loop_ngram, 0)
        self.assertEqual(defaults.thinking_loop_ngram_repeats, 4)
        parsed = ap.parse_args(["--thinking-loop-ngram", "8", "--thinking-loop-ngram-repeats", "5"])
        self.assertEqual(parsed.thinking_loop_ngram, 8)
        self.assertEqual(parsed.thinking_loop_ngram_repeats, 5)


if __name__ == "__main__":
    unittest.main()

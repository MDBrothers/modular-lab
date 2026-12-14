"""Unit tests for Qwen4 ChatML tools, reasoning split, streaming parser, sampling, and MEF fingerprint."""
from __future__ import annotations

import json
import socket
import unittest

import numpy as np

from modular_lab.models.qwen4.decoder import Qwen4MAXDecoder, _compute_mef_fingerprint
from modular_lab.models.qwen4.gguf_tokenizer import Qwen4GGUFTokenizer, resolve_reasoning_effort
from modular_lab.models.qwen4.server import (
    ChatStreamParser,
    ThinkLoopDetector,
    _is_socket_disconnected,
    _pil_to_rgb_composited,
    parse_sampling_params,
    parse_tool_call_block,
)


class _DummyField:
    def __init__(self, val):
        self._val = val

    def contents(self):
        return self._val


class _DummyReader:
    def __init__(self):
        # Minimal valid byte-level BPE vocab + special tokens
        vocab = [chr(97 + i) for i in range(26)] + [
            " ", "\n", "{", "}", ":", '"', "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
        ]
        ttypes = [1] * 32 + [3] * (len(vocab) - 32)
        self.fields = {
            "tokenizer.ggml.tokens": _DummyField(vocab),
            "tokenizer.ggml.merges": _DummyField([]),
            "tokenizer.ggml.token_type": _DummyField(ttypes),
            "tokenizer.ggml.eos_token_id": _DummyField(vocab.index("<|endoftext|>")),
        }


class _DummyLoader:
    def __init__(self):
        self.readers = [_DummyReader()]


class TestServerProtocol(unittest.TestCase):
    def test_effort_resolution(self):
        self.assertEqual(resolve_reasoning_effort(None, None), "high")
        self.assertEqual(resolve_reasoning_effort(False, None), "off")
        self.assertEqual(resolve_reasoning_effort(None, "none"), "off")
        self.assertEqual(resolve_reasoning_effort(None, "low"), "low")
        self.assertEqual(resolve_reasoning_effort(None, "medium"), "high")
        self.assertEqual(resolve_reasoning_effort(True, "xhigh"), "xhigh")

    def test_format_chat_tools_and_history(self):
        tok = Qwen4GGUFTokenizer(_DummyLoader())
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "blender_inspect_asset",
                    "description": "Inspect mesh",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input_path": {"type": "string"},
                            "verbose": {"type": "boolean"},
                        },
                        "required": ["input_path"],
                    },
                },
            }
        ]
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": [{"type": "text", "text": "Check"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
            {
                "role": "assistant",
                "reasoning_content": "Let me inspect it.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "blender_inspect_asset", "arguments": '{"input_path":"a.glb","verbose":true}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"tris": 10000}'},
        ]
        s_low = tok.format_chat(msgs, tools=tools, reasoning_effort="low")
        self.assertIn("Reasoning effort is set to low.", s_low)
        self.assertIn("<tools>", s_low)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", s_low)
        self.assertIn("<think>Let me inspect it.</think>", s_low)
        self.assertIn("<function=blender_inspect_asset>\n<parameter=input_path>\na.glb\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n</function>", s_low)
        self.assertTrue(s_low.endswith("<|im_start|>assistant\n<think>"))

        s_off = tok.format_chat([{"role": "user", "content": "hi"}], reasoning_effort="off")
        self.assertIn("Reasoning effort is set to off.", s_off)
        self.assertTrue(s_off.endswith("<|im_start|>assistant\n<think></think>"))

    def test_parse_tool_call_xml_and_json_fallback(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "clean_game_mesh",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input_path": {"type": "string"},
                            "target_tris": {"type": "integer"},
                            "lods": {"type": "array"},
                            "ground_pivot": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        block = (
            "\n<function=clean_game_mesh>\n"
            "<parameter=input_path>\n1234\n</parameter>\n"
            "<parameter=target_tris>\n10000\n</parameter>\n"
            "<parameter=lods>\n[0.5, 0.25]\n</parameter>\n"
            "<parameter=ground_pivot>\ntrue\n</parameter>\n"
            "</function>\n"
        )
        calls = parse_tool_call_block(block, tools)
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(calls[0]["function"]["name"], "clean_game_mesh")
        # Schema forces "string" even when text looks numeric!
        self.assertEqual(args["input_path"], "1234")
        self.assertEqual(args["target_tris"], 10000)
        self.assertEqual(args["lods"], [0.5, 0.25])
        self.assertIs(args["ground_pivot"], True)

        jcalls = parse_tool_call_block('{"name":"ping","arguments":{"x":2}}', [])
        self.assertEqual(len(jcalls), 1)
        self.assertEqual(jcalls[0]["function"]["name"], "ping")
        self.assertEqual(json.loads(jcalls[0]["function"]["arguments"]), {"x": 2})

    def test_streaming_parser_chunk_boundaries(self):
        raw = (
            "Need to check mesh.</think>\n"
            "Inspecting now:\n"
            "<tool_call>\n<function=inspect>\n<parameter=path>\nhero.glb\n</parameter>\n</function>\n</tool_call>\n"
            "Done."
        )
        # Feed 2 characters at a time across every possible tag boundary!
        p = ChatStreamParser(start_in_think=True, tools=[])
        evs = []
        for i in range(0, len(raw), 2):
            evs.extend(p.feed(raw[i : i + 2]))
        evs.extend(p.flush())

        r_txt = "".join(e["reasoning_content"] for e in evs if "reasoning_content" in e)
        c_txt = "".join(e["content"] for e in evs if "content" in e)
        tcs = [tc for e in evs if "tool_calls" in e for tc in e["tool_calls"]]

        self.assertEqual(r_txt, "Need to check mesh.")
        self.assertNotIn("</think>", r_txt)
        self.assertNotIn("<tool_call>", c_txt)
        self.assertEqual(c_txt, "Inspecting now:\nDone.")
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "inspect")
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"path": "hero.glb"})

    def test_sampling_penalties_and_seed(self):
        logits = np.array([10.0, 9.5, 8.0, 2.0, -5.0], dtype=np.float32)
        p_raw = Qwen4MAXDecoder._logits_to_probs(logits, temperature=0.8, top_p=1.0, top_k=2)
        self.assertGreater(p_raw[0], 0.0)
        self.assertGreater(p_raw[1], 0.0)
        self.assertEqual(p_raw[2], 0.0)

        p_min = Qwen4MAXDecoder._logits_to_probs(logits, temperature=1.0, top_p=1.0, min_p=0.5)
        self.assertEqual(p_min[2], 0.0)

        penalized = Qwen4MAXDecoder.apply_penalties(logits, recent_tokens=[0], repeat_penalty=2.0, presence_penalty=1.0)
        self.assertLess(penalized[0], logits[1])  # tok 0 dropped from 10 to 4.0 -> tok 1 wins

        s1 = Qwen4MAXDecoder.sample_logits(logits, temperature=0.7, top_p=0.9, rng=np.random.default_rng(42))
        s2 = Qwen4MAXDecoder.sample_logits(logits, temperature=0.7, top_p=0.9, rng=np.random.default_rng(42))
        self.assertEqual(s1, s2)

    def test_mef_fingerprint_stable(self):
        fp1 = _compute_mef_fingerprint("gfx1151", True, False, 16, 512)
        fp2 = _compute_mef_fingerprint("gfx1151", True, False, 16, 512)
        fp3 = _compute_mef_fingerprint("gfx1151", False, False, 16, 512)
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_qwen4_pretokenizer_underscore_hyphen_digits_and_specials(self):
        vocab = (
            [chr(97 + i) for i in range(26)]
            + [str(d) for d in range(10)]
            + ["-", "_", "Ġ", "Ċ"]
            + [
                "ap", "pl", "pli", "plia", "plian", "plianc", "pliance",
                "-m", "-me", "-med", "-medi", "-media",
                "_m", "_me", "_med", "_medi", "_media",
                "_s", "_st", "_sta", "_stat", "_statu", "_status",
                "ĊĊ",
                "_direct",
            ]
        )
        specials = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<tool_call>",
            "</tool_call>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ]
        ttypes = [1] * len(vocab) + [3] * len(specials)
        vocab = vocab + specials
        merges = [
            "a p",
            "p l", "pl i", "pli a", "plia n", "plian c", "plianc e",
            "- m", "-m e", "-me d", "-med i", "-medi a",
            "_ m", "_m e", "_me d", "_med i", "_medi a",
            "_ s", "_s t", "_st a", "_sta t", "_stat u", "_statu s",
            "Ċ Ċ",
        ]

        class _Qwen4PreReader:
            fields = {
                "tokenizer.ggml.pre": _DummyField("qwen4"),
                "tokenizer.ggml.tokens": _DummyField(vocab),
                "tokenizer.ggml.merges": _DummyField(merges),
                "tokenizer.ggml.token_type": _DummyField(ttypes),
                "tokenizer.ggml.eos_token_id": _DummyField(vocab.index("<|endoftext|>")),
            }

        class _Qwen4PreLoader:
            readers = [_Qwen4PreReader()]

        tok = Qwen4GGUFTokenizer(_Qwen4PreLoader())
        self.assertEqual(tok.pre_tokenizer_name, "qwen4")

        # Hyphen and underscore must attach to the following word rather than splitting standalone
        ids_ident = tok.encode("appliance-media_media_status")
        self.assertEqual(
            ids_ident,
            [tok.vocab[t] for t in ("ap", "pliance", "-media", "_media", "_status")],
        )

        # ignore_merges=True must emit whole-vocab pre-tokens directly even without merges
        self.assertEqual(tok.encode("_direct"), [tok.vocab["_direct"]])

        # Digits split individually per \p{N}
        self.assertEqual(tok.encode("2026"), [tok.vocab[d] for d in ("2", "0", "2", "6")])

        # Double newline coalesces to ĊĊ
        self.assertEqual(tok.encode("\n\n"), [tok.vocab["ĊĊ"]])

        # Special tokens and round-trip decode remain exact
        chat = (
            "<|im_start|>assistant\n<tool_call>"
            "appliance-media_media_status"
            "</tool_call><|vision_start|><|image_pad|><|vision_end|><|im_end|>"
        )
        chat_ids = tok.encode(chat)
        for sp in ("<|im_start|>", "<tool_call>", "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|im_end|>"):
            self.assertIn(tok.vocab[sp], chat_ids)
        self.assertEqual(tok.decode(chat_ids, skip_special_tokens=False), chat)

    def test_parse_sampling_params_defaults_and_explicit_zero(self):
        d = parse_sampling_params({})
        self.assertEqual(d, {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.05,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.5,
            "seed": None,
        })

        d_none = parse_sampling_params({"temperature": None, "top_k": None, "presence_penalty": None})
        self.assertEqual(d_none, d)

        d_zero = parse_sampling_params({
            "temperature": 0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "seed": 7,
        })
        self.assertEqual(d_zero, {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "seed": 7,
        })

    def test_boolean_coercion_and_think_loop_detector(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "appliance-media_media_status",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dry-run": {"type": "boolean"},
                            "verbose": {"type": "boolean"},
                            "label": {"type": "string"},
                        },
                    },
                },
            }
        ]
        block = (
            "\n<function=appliance-media_media_status>\n"
            "<parameter=dry-run>\nTrue\n</parameter>\n"
            "<parameter=verbose>\nFALSE\n</parameter>\n"
            "<parameter=label>\nTrue\n</parameter>\n"
            "</function>\n"
        )
        calls = parse_tool_call_block(block, tools)
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertIs(args["dry-run"], True)
        self.assertIs(args["verbose"], False)
        self.assertEqual(args["label"], "True")

        # 1) Normal non-repetitive thinking should not trigger
        det = ThinkLoopDetector(in_think=True, think_end_id=999)
        for tid in range(100, 320):
            self.assertIsNone(det.feed(tid))

        # 2) Repeated 12-token phrase inside <think> triggers close_think and disarms
        phrase = list(range(500, 512))
        actions = [det.feed(tid) for _ in range(10) for tid in phrase]
        self.assertIn("close_think", actions)
        self.assertFalse(det.in_think)

        # 3) Explicit </think> disarms <think> phase, while post-think exact period loop triggers stop
        det2 = ThinkLoopDetector(in_think=True, think_end_id=999)
        for tid in range(10, 40):
            self.assertIsNone(det2.feed(tid))
        self.assertIsNone(det2.feed(999))
        self.assertFalse(det2.in_think)
        post_phrase = [42, 43, 44, 45, 46]
        post_actions = [det2.feed(tid) for _ in range(30) for tid in post_phrase]
        self.assertIn("stop", post_actions)

        # 4) RGBA transparent magenta garbage composites cleanly to dark matte instead of leaking (255, 0, 255)
        from PIL import Image

        im = Image.new("RGBA", (4, 4), (255, 0, 255, 0))
        im.putpixel((1, 1), (200, 150, 50, 255))
        rgb = _pil_to_rgb_composited(im)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.getpixel((0, 0)), (32, 34, 40))
        self.assertEqual(rgb.getpixel((1, 1)), (200, 150, 50))

    def test_socket_disconnect_detection(self):
        a, b = socket.socketpair()
        try:
            self.assertFalse(_is_socket_disconnected(a))
            b.close()
            self.assertTrue(_is_socket_disconnected(a))
            self.assertFalse(_is_socket_disconnected(None))
        finally:
            a.close()
            try:
                b.close()
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()

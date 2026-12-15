"""OpenAI-compatible HTTP Server for Qwen4-35B-A3B on Modular MAX 27.1 + Mojo 1.4 + Layer-40 MTP.

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/completions        (supports stream=false & SSE stream=true)
  - POST /v1/chat/completions   (supports Qwen4 ChatML, tools/tool_calls, reasoning_content, sampling, SSE)
"""
from __future__ import annotations

import argparse
import atexit
import base64
import gc
import hashlib
import http.client
import io
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from .decoder import Qwen4MAXDecoder, select_slot_candidate
from .gguf_tokenizer import Qwen4GGUFTokenizer, order_chat_messages, resolve_reasoning_effort

DEFAULT_MODEL_ID = "qwen4-35b-a3b-abliterated"
DEFAULT_MEF_DIR = str(Path.home() / ".cache" / "modular-lab" / "mefs")
DEFAULT_CACHE_DIR = str(Path.home() / ".cache" / "modular-lab" / "snapshots")

DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_MIN_P = 0.05
DEFAULT_REPEAT_PENALTY = 1.0
DEFAULT_PRESENCE_PENALTY = 0.5


def parse_sampling_params(body: dict[str, Any]) -> dict[str, Any]:
    """Resolve OpenAI/llama.cpp sampling fields with Qwen4 anti-loop defaults when omitted or None."""
    def _f(key: str, default: float) -> float:
        val = body.get(key)
        return default if val is None else float(val)

    def _i(key: str, default: int) -> int:
        val = body.get(key)
        return default if val is None else int(val)

    raw_seed = body.get("seed")
    return {
        "temperature": _f("temperature", DEFAULT_TEMPERATURE),
        "top_p": _f("top_p", DEFAULT_TOP_P),
        "top_k": _i("top_k", DEFAULT_TOP_K),
        "min_p": _f("min_p", DEFAULT_MIN_P),
        "repeat_penalty": _f("repeat_penalty", DEFAULT_REPEAT_PENALTY),
        "presence_penalty": _f("presence_penalty", DEFAULT_PRESENCE_PENALTY),
        "seed": int(raw_seed) if raw_seed is not None else None,
    }

_FN_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)


def _default_shards_from_env() -> list[str]:
    raw = os.environ.get("QWEN4_GGUF_SHARDS", "").strip()
    return [s for s in raw.split(":") if s] if raw else []


def resolve_mmproj_path(shards: list[str], mmproj: str | None = None, no_vision: bool = False) -> str | None:
    if no_vision:
        return None
    if mmproj:
        return str(Path(mmproj))
    if shards:
        cand = Path(shards[0]).parent / "mmproj-BF16.gguf"
        if cand.is_file():
            return str(cand)
    return None


_SAFE_SNAPSHOT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def resolve_snapshot_path(cache_dir: str | Path | None, filename: str) -> Path:
    """Validate snapshot filename strictly inside `cache_dir` (prevents path traversal)."""
    if not cache_dir or not str(cache_dir).strip():
        raise ValueError("Snapshot cache_dir is disabled")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Missing snapshot filename")
    name = filename.strip()
    if "/" in name or "\\" in name or ".." in name or Path(name).name != name:
        raise ValueError(f"Invalid snapshot filename: {filename!r}")
    if not _SAFE_SNAPSHOT_RE.fullmatch(name):
        raise ValueError(f"Invalid snapshot filename characters: {filename!r}")
    if not name.endswith(".npz"):
        name += ".npz"
    root = Path(cache_dir).expanduser().resolve()
    target = (root / name).resolve()
    if target.parent != root:
        raise ValueError(f"Snapshot path escaped cache_dir: {filename!r}")
    return target


def _pil_to_rgb_composited(im: Image.Image) -> Image.Image:
    """Composite RGBA/LA/PA images over a neutral dark matte so alpha=0 RGB garbage never leaks to ViT."""
    if im.mode in ("RGBA", "LA", "PA"):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (32, 34, 40, 255))
        bg.paste(rgba, (0, 0), rgba)
        return bg.convert("RGB")
    return im.convert("RGB")


def _decode_image_part(part: dict[str, Any]) -> Image.Image:
    url = ""
    img_url = part.get("image_url")
    if isinstance(img_url, dict):
        url = str(img_url.get("url") or "")
    elif isinstance(img_url, str):
        url = img_url
    elif isinstance(part.get("url"), str):
        url = str(part["url"])
    elif isinstance(part.get("data"), str):
        raw = base64.b64decode(part["data"])
        return _pil_to_rgb_composited(Image.open(io.BytesIO(raw)))

    if not url:
        raise ValueError("Empty image reference in content part")
    if url.startswith("data:"):
        header, _, b64 = url.partition(",")
        if ";base64" not in header:
            raise ValueError(f"Unsupported non-base64 data URI: {header[:40]}")
        raw = base64.b64decode(b64)
        return _pil_to_rgb_composited(Image.open(io.BytesIO(raw)))
    if url.startswith("file://"):
        p = Path(url[len("file://") :])
        return _pil_to_rgb_composited(Image.open(p))
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "modular-lab-qwen4/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(32 * 1024 * 1024)
        return _pil_to_rgb_composited(Image.open(io.BytesIO(raw)))
    return _pil_to_rgb_composited(Image.open(Path(url)))


def extract_ordered_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    """Extract and decode image inputs across ordered ChatML messages (user + tool + etc.)."""
    imgs: list[Image.Image] = []
    for msg in order_chat_messages(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("image", "image_url"):
                imgs.append(_decode_image_part(item))
    return imgs


def expand_vision_placeholders(prompt_str: str, image_grids: list[tuple[int, int, int]]) -> str:
    """Replace each single `<|vision_start|><|image_pad|><|vision_end|>` placeholder with `ph * pw` pads."""
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    pieces = prompt_str.split(marker)
    if len(pieces) - 1 != len(image_grids):
        raise ValueError(f"Expected {len(image_grids)} vision markers, found {len(pieces) - 1}")
    out: list[str] = [pieces[0]]
    for idx, (_pt, ph, pw) in enumerate(image_grids):
        n_vis = ph * pw
        out.append("<|vision_start|>" + ("<|image_pad|>" * n_vis) + "<|vision_end|>")
        out.append(pieces[idx + 1])
    return "".join(out)


def _pending_prefix_len(buf: str, tag: str) -> int:
    """Return length of longest suffix of `buf` that matches a non-empty strict prefix of `tag`."""
    max_k = min(len(buf), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if buf.endswith(tag[:k]):
            return k
    return 0


def _coerce_param_value(raw_val: str, schema_type: str | None = None) -> Any:
    val = raw_val
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]

    if schema_type == "string":
        return val
    stripped = val.strip()
    if schema_type == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    if schema_type in ("integer", "number", "boolean", "array", "object"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return val
    # Auto-detect structured JSON scalars/containers without altering unquoted file paths
    if stripped in ("true", "false", "null") or (
        stripped and (stripped[0] in "{[" or (stripped[0].isdigit() or stripped[0] == "-"))
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return val
    return val


def parse_tool_call_block(block: str, tools: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Parse inner contents of a <tool_call>...</tool_call> block into OpenAI tool_call dicts."""
    param_types_by_fn: dict[str, dict[str, str]] = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        fname = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if fname and isinstance(props, dict):
            param_types_by_fn[str(fname)] = {str(k): str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)}

    calls: list[dict[str, Any]] = []
    fn_matches = list(_FN_RE.finditer(block))
    if fn_matches:
        for fm in fn_matches:
            fname = fm.group(1).strip()
            body = fm.group(2)
            schema_types = param_types_by_fn.get(fname, {})
            args_dict: dict[str, Any] = {}
            for pm in _PARAM_RE.finditer(body):
                pname = pm.group(1).strip()
                pval = _coerce_param_value(pm.group(2), schema_types.get(pname))
                args_dict[pname] = pval
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
        return calls

    # Fallback: JSON payload inside <tool_call>{...}</tool_call>
    stripped = block.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and "name" in obj:
                raw_args = obj.get("arguments", {})
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": str(obj["name"]), "arguments": args_str},
                })
        except json.JSONDecodeError:
            pass
    return calls


class ChatStreamParser:
    """Incremental parser splitting Qwen4 <think>...</think> and <tool_call>...</tool_call> safely."""

    def __init__(self, start_in_think: bool = True, tools: list[dict[str, Any]] | None = None):
        self.in_think = start_in_think
        self.in_tool = False
        self.tools = tools or []
        self.buf = ""
        self.tool_buf = ""
        self.skip_one_nl = False
        self.tool_calls_emitted: list[dict[str, Any]] = []

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        """Consume newly decoded raw text and emit ordered events for delta fields."""
        self.buf += chunk
        events: list[dict[str, Any]] = []

        while self.buf:
            if self.skip_one_nl:
                self.skip_one_nl = False
                if self.buf.startswith("\n"):
                    self.buf = self.buf[1:]
                    if not self.buf:
                        break

            if self.in_think:
                end_idx = self.buf.find("</think>")
                if end_idx >= 0:
                    r_text = self.buf[:end_idx]
                    if r_text:
                        events.append({"reasoning_content": r_text})
                    self.buf = self.buf[end_idx + len("</think>") :]
                    self.in_think = False
                    self.skip_one_nl = True
                    continue
                hold = _pending_prefix_len(self.buf, "</think>")
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    events.append({"reasoning_content": self.buf[:emit_n]})
                    self.buf = self.buf[emit_n:]
                break

            if self.in_tool:
                self.tool_buf += self.buf
                self.buf = ""
                end_idx = self.tool_buf.find("</tool_call>")
                if end_idx >= 0:
                    block = self.tool_buf[:end_idx]
                    rest = self.tool_buf[end_idx + len("</tool_call>") :]
                    self.tool_buf = ""
                    self.in_tool = False
                    parsed = parse_tool_call_block(block, self.tools)
                    if parsed:
                        delta_calls = []
                        for tc in parsed:
                            idx = len(self.tool_calls_emitted)
                            self.tool_calls_emitted.append(tc)
                            delta_calls.append({"index": idx, **tc})
                        events.append({"tool_calls": delta_calls})
                    else:
                        events.append({"content": f"<tool_call>{block}</tool_call>"})
                    self.buf = rest
                    self.skip_one_nl = True
                    continue
                break

            # Normal content mode: watch for <tool_call> (and rare <think>)
            tc_idx = self.buf.find("<tool_call>")
            th_idx = self.buf.find("<think>")
            candidates = [(i, tag) for i, tag in ((tc_idx, "<tool_call>"), (th_idx, "<think>")) if i >= 0]
            if candidates:
                idx, tag = min(candidates, key=lambda x: x[0])
                if idx > 0:
                    events.append({"content": self.buf[:idx]})
                self.buf = self.buf[idx + len(tag) :]
                if tag == "<tool_call>":
                    self.in_tool = True
                    self.tool_buf = ""
                else:
                    self.in_think = True
                continue

            hold = max(_pending_prefix_len(self.buf, "<tool_call>"), _pending_prefix_len(self.buf, "<think>"))
            emit_n = len(self.buf) - hold
            if emit_n > 0:
                events.append({"content": self.buf[:emit_n]})
                self.buf = self.buf[emit_n:]
            break

        return events

    def flush(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self.in_tool:
            raw = "<tool_call>" + self.tool_buf + self.buf
            self.tool_buf = ""
            self.buf = ""
            self.in_tool = False
            if raw:
                events.append({"content": raw})
        elif self.buf:
            key = "reasoning_content" if self.in_think else "content"
            events.append({key: self.buf})
            self.buf = ""
        return events


class ThinkLoopDetector:
    """Detect pathological repetition loops in <think> or response tokens and break cleanly."""

    def __init__(
        self,
        in_think: bool,
        think_end_id: int | None,
        min_think_tokens: int = 192,
        window: int = 256,
        ngram: int = 12,
        ngram_repeats: int = 5,
        exact_periods: int = 4,
        post_think_periods: int = 6,
    ):
        self.in_think = bool(in_think)
        self.think_end_id = think_end_id
        self.min_think_tokens = int(min_think_tokens)
        self.window = int(window)
        self.ngram = int(ngram)
        self.ngram_repeats = int(ngram_repeats)
        self.exact_periods = int(exact_periods)
        self.post_think_periods = int(post_think_periods)
        self.think_broken = False
        self.tokens: list[int] = []
        self.phase_tokens: list[int] = []

    @staticmethod
    def _has_exact_tail_repeat(seq: list[int], min_period: int, max_period: int, repeats: int) -> bool:
        n = len(seq)
        for p in range(min_period, max_period + 1):
            need = p * repeats
            if n < need:
                break
            tail = seq[n - need :]
            block = tail[-p:]
            if tail == block * repeats:
                return True
        return False

    def feed(self, tok_id: int) -> str | None:
        self.tokens.append(tok_id)
        if self.in_think and self.think_end_id is not None and tok_id == self.think_end_id:
            self.in_think = False
            self.phase_tokens = []
            return None

        self.phase_tokens.append(tok_id)
        if len(self.phase_tokens) > self.window * 2:
            self.phase_tokens = self.phase_tokens[-self.window :]

        if self.in_think and not self.think_broken and len(self.phase_tokens) >= self.min_think_tokens:
            tail_win = self.phase_tokens[-self.window :]
            loop_hit = self._has_exact_tail_repeat(tail_win, 4, 64, self.exact_periods)
            if not loop_hit and len(tail_win) >= self.ngram * self.ngram_repeats:
                counts: dict[tuple[int, ...], int] = {}
                k = self.ngram
                for i in range(len(tail_win) - k + 1):
                    g = tuple(tail_win[i : i + k])
                    c = counts.get(g, 0) + 1
                    if c >= self.ngram_repeats:
                        loop_hit = True
                        break
                    counts[g] = c
            if loop_hit:
                self.think_broken = True
                self.in_think = False
                self.phase_tokens = []
                return "close_think"
        elif not self.in_think and len(self.phase_tokens) >= 128:
            tail_win = self.phase_tokens[-self.window :]
            if self._has_exact_tail_repeat(tail_win, 4, 48, self.post_think_periods):
                return "stop"
        return None


class _RequestCancelled(Exception):
    """Raised when the HTTP client closes its connection mid-prefill or mid-decode."""


def _is_socket_disconnected(sock: socket.socket | None) -> bool:
    """Return True if the peer TCP socket has closed/EOF'd without blocking."""
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        return len(sock.recv(1, socket.MSG_PEEK)) == 0
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True


class Qwen4EngineServer:
    def __init__(
        self,
        shards: list[str],
        model_id: str = DEFAULT_MODEL_ID,
        max_seq: int = 524_288,
        initial_kv_cap: int = 4096,
        enable_mtp: bool = True,
        enable_prefix_cache: bool = True,
        mef_cache_dir: str | None = DEFAULT_MEF_DIR,
        mmproj_path: str | None = None,
        num_slots: int = 4,
        cache_dir: str | None = DEFAULT_CACHE_DIR,
        idle_shrink_s: float | None = None,
    ):
        self.shards = list(shards)
        self.model_id = model_id
        self.max_seq = max_seq
        self.initial_kv_cap = initial_kv_cap
        self.enable_mtp = enable_mtp
        self.enable_prefix_cache = enable_prefix_cache
        self.mef_cache_dir = mef_cache_dir
        self.mmproj_path = mmproj_path
        self.num_slots = max(1, int(num_slots))
        self.cache_dir = cache_dir if cache_dir and str(cache_dir).strip() else None
        if idle_shrink_s is None:
            idle_shrink_s = float(os.environ.get("QWEN4_IDLE_SHRINK_S", "900"))
        self.idle_shrink_s = max(0.0, float(idle_shrink_s))

        self.lock = threading.Lock()
        self.slot_cond = threading.Condition()
        self.lifecycle_lock = threading.Lock()
        self._unloading = False
        self.last_stats: dict[str, Any] = {}
        self._vit_lock = threading.Lock()
        self._vit_cache: dict[str, tuple[np.ndarray, tuple[int, int, int]]] = {}

        self.dec: Qwen4MAXDecoder | None = self._create_decoder()
        self.tok = Qwen4GGUFTokenizer(self.dec.loader)
        if self.idle_shrink_s > 0:
            threading.Thread(target=self._idle_slot_sweeper, daemon=True, name="qwen4-slot-sweeper").start()

    def _idle_slot_sweeper(self) -> None:
        while True:
            time.sleep(60.0)
            dec = self.dec
            if dec is None or self._unloading:
                continue
            try:
                with self.slot_cond:
                    if self.dec is not dec or self._unloading:
                        continue
                    with self.lock:
                        shrunk = dec.shrink_idle_slots(max_idle_s=self.idle_shrink_s)
                if shrunk:
                    print(f"[Qwen4MAX Server] Shrunk idle oversized KV slot(s) {shrunk} -> {dec.initial_kv_cap}.", flush=True)
            except Exception as exc:
                print(f"[Qwen4MAX Server] Idle slot sweeper warning: {exc}", flush=True)

    def _create_decoder(self) -> Qwen4MAXDecoder:
        return Qwen4MAXDecoder(
            self.shards,
            max_seq=self.max_seq,
            warm_ple=True,
            warm_ple_async=True,
            enable_mtp=self.enable_mtp,
            initial_kv_cap=self.initial_kv_cap,
            mef_cache_dir=self.mef_cache_dir,
            mmproj_path=self.mmproj_path,
            num_slots=self.num_slots,
        )

    @property
    def loaded(self) -> bool:
        return self.dec is not None

    def ensure_loaded(self) -> Qwen4MAXDecoder:
        dec = self.dec
        if dec is not None:
            return dec
        with self.lifecycle_lock:
            if self.dec is None:
                print(f"[Qwen4MAX Server] Reloading model '{self.model_id}' (warm MEF={self.mef_cache_dir})...", flush=True)
                new_dec = self._create_decoder()
                with self.slot_cond:
                    self.dec = new_dec
                    self._unloading = False
                    self.slot_cond.notify_all()
            assert self.dec is not None
            return self.dec

    def unload_model(self, wait: bool = True, timeout: float = 120.0) -> dict[str, Any]:
        with self.lifecycle_lock:
            with self.slot_cond:
                if self.dec is None:
                    return {"status": "unloaded", "already_unloaded": True}
                if not wait and any(s.in_use for s in self.dec.slots):
                    raise RuntimeError("Active inference slot in use")
                self._unloading = True
                deadline = time.monotonic() + timeout
                while self.dec is not None and any(s.in_use for s in self.dec.slots):
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self._unloading = False
                        self.slot_cond.notify_all()
                        raise TimeoutError("Timed out waiting for active slots before unload")
                    self.slot_cond.wait(timeout=min(1.0, rem))
                dec = self.dec

            if dec is not None:
                with self.lock:
                    dec.unload()
            with self.slot_cond:
                self.dec = None
                self._unloading = False
                self.slot_cond.notify_all()
            gc.collect()
            print(f"[Qwen4MAX Server] Unloaded '{self.model_id}' and released GPU buffers.", flush=True)
            return {"status": "unloaded", "already_unloaded": False}

    def _acquire_slot_blocking(
        self,
        prompt_ids: list[int],
        has_images: bool,
        image_hashes: list[str] | None = None,
        timeout: float = 300.0,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[Qwen4MAXDecoder, int, int]:
        deadline = time.monotonic() + timeout
        while True:
            if cancel_check is not None and cancel_check():
                raise _RequestCancelled()
            dec = self.ensure_loaded()
            with self.slot_cond:
                while self.dec is dec and (self._unloading or all(s.in_use for s in dec.slots)):
                    if cancel_check is not None and cancel_check():
                        raise _RequestCancelled()
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("All inference slots busy")
                    self.slot_cond.wait(timeout=min(0.25, rem))
                if cancel_check is not None and cancel_check():
                    raise _RequestCancelled()
                if self.dec is not dec or self._unloading:
                    continue
                slot_id, matched_len = select_slot_candidate(
                    dec.slots, prompt_ids=prompt_ids, has_images=has_images, image_hashes=image_hashes
                )
                s = dec.slots[slot_id]
                s.in_use = True
                s.last_used = time.monotonic()
                return dec, slot_id, matched_len

    def stream_tokens(
        self,
        prompt_ids: list[int],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        stop_strings: list[str] | None = None,
        images: list[Image.Image] | None = None,
        formatted_prompt: str | None = None,
        start_in_think: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[list[int], dict[str, Any] | None]]:
        """Yields batches of newly committed token IDs with cooperative per-chunk/cycle locking across slots."""
        eos_ids = self.tok.eos_ids
        stop_strings = stop_strings or []
        rng = np.random.default_rng(seed)
        has_images = bool(images)
        think_end_id = self.tok.vocab.get("</think>")
        loop_det = ThinkLoopDetector(in_think=start_in_think, think_end_id=think_end_id)

        img_hashes: list[str] = []
        embs: list[np.ndarray] = []
        grids: list[tuple[int, int, int]] = []
        t_vit = 0.0
        if images:
            t_v0 = time.perf_counter()
            assert formatted_prompt is not None
            for img in images:
                h = hashlib.sha256()
                h.update(f"{img.mode}|{img.size[0]}x{img.size[1]}|".encode("ascii"))
                h.update(img.tobytes())
                ih = h.hexdigest()[:16]
                img_hashes.append(ih)
                with self._vit_lock:
                    cached = self._vit_cache.get(ih)
                if cached is None:
                    if cancel_check is not None and cancel_check():
                        raise _RequestCancelled()
                    dec_enc = self.ensure_loaded()
                    assert dec_enc.vision is not None
                    with self.lock:
                        with self._vit_lock:
                            cached = self._vit_cache.get(ih)
                        if cached is None:
                            emb, g_thw = dec_enc.vision.encode_image(img)
                            cached = (emb, g_thw)
                            with self._vit_lock:
                                if len(self._vit_cache) >= 32:
                                    self._vit_cache.pop(next(iter(self._vit_cache)))
                                self._vit_cache[ih] = cached
                embs.append(cached[0])
                grids.append(cached[1])
            expanded_prompt = expand_vision_placeholders(formatted_prompt, grids)
            prompt_ids = self.tok.encode(expanded_prompt)
            t_vit = time.perf_counter() - t_v0

        dec, slot_id, matched_len = self._acquire_slot_blocking(
            prompt_ids, has_images=has_images, image_hashes=img_hashes or None, cancel_check=cancel_check
        )
        use_mtp = dec.enable_mtp and max_tokens >= 2
        prefill_done = False

        def _yield_gpu() -> None:
            self.lock.release()
            try:
                time.sleep(0.0005)
            finally:
                self.lock.acquire()
            dec.bind_slot(slot_id)
            if cancel_check is not None and cancel_check():
                raise _RequestCancelled()

        try:
            with self.lock:
                dec.bind_slot(slot_id)
                if matched_len == 0 and dec.kv_cap > 65536:
                    dec.reset_state(shrink_kv=True)
                dec.slots[slot_id].has_images = has_images

                t_pre0 = time.perf_counter()
                if images:
                    if self.enable_prefix_cache:
                        logits0, cache_info = dec.prefill_multimodal_cached(
                            prompt_ids, embs, grids, img_hashes, sync_mtp=use_mtp, yield_hook=_yield_gpu
                        )
                    else:
                        dec.reset_state(shrink_kv=False)
                        logits0 = dec.prefill_multimodal(
                            prompt_ids, embs, grids, sync_mtp=use_mtp, yield_hook=_yield_gpu
                        )
                        cache_info = {
                            "hit_type": "multimodal",
                            "cached_tokens": 0,
                            "prefilled_tokens": len(prompt_ids),
                            "total_prompt_tokens": len(prompt_ids),
                        }
                    assert logits0 is not None
                elif self.enable_prefix_cache:
                    logits0, cache_info = dec.prefill_cached(prompt_ids, sync_mtp=use_mtp, yield_hook=_yield_gpu)
                else:
                    dec.reset_state(shrink_kv=False)
                    logits0 = dec.prefill(prompt_ids, sync_mtp=use_mtp, yield_hook=_yield_gpu)
                    cache_info = {
                        "hit_type": "disabled",
                        "cached_tokens": 0,
                        "prefilled_tokens": len(prompt_ids),
                        "total_prompt_tokens": len(prompt_ids),
                    }
                dec.dev.synchronize()
                prefill_done = True
                t_pre = (time.perf_counter() - t_pre0) + t_vit
                slot_pos = dec.pos
                slot_kv_cap = dec.kv_cap
                if cancel_check is not None and cancel_check():
                    raise _RequestCancelled()

            recent = list(prompt_ids[-256:])
            first_tok = dec.sample_logits(
                logits0,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                recent_tokens=recent,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
                rng=rng,
            )
            generated: list[int] = []
            draft_total = 0
            draft_acc = 0
            cycles = 0

            if first_tok not in eos_ids:
                generated.append(first_tok)
                recent.append(first_tok)
                loop_det.feed(first_tok)
                yield [first_tok], None
            else:
                stats = {
                    "slot": slot_id,
                    "prompt_n": len(prompt_ids),
                    "prompt_cached_n": cache_info["cached_tokens"],
                    "prompt_prefilled_n": cache_info["prefilled_tokens"],
                    "cache_hit_type": cache_info["hit_type"],
                    "kv_cap": slot_kv_cap,
                    "prompt_ms": round(t_pre * 1e3, 2),
                    "prompt_per_second": round(cache_info["prefilled_tokens"] / max(1e-6, t_pre), 2),
                    "predicted_n": 0,
                    "predicted_ms": 0.0,
                    "predicted_per_second": 0.0,
                    "draft_n": 0,
                    "draft_n_accepted": 0,
                }
                self.last_stats = stats
                yield [], stats
                return

            t_gen0 = time.perf_counter()
            cur_tok = first_tok
            finish_reason = "length"

            if not use_mtp:
                while len(generated) < max_tokens and slot_pos + 2 < dec.max_seq:
                    if cancel_check is not None and cancel_check():
                        raise _RequestCancelled()
                    with self.lock:
                        dec.bind_slot(slot_id)
                        logits = dec.step(cur_tok, return_logits=True, sync_mtp=False)
                        slot_pos = dec.pos
                        slot_kv_cap = dec.kv_cap
                    assert logits is not None
                    nxt = dec.sample_logits(
                        logits,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        recent_tokens=recent,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        rng=rng,
                    )
                    if nxt in eos_ids:
                        finish_reason = "stop"
                        break
                    generated.append(nxt)
                    recent.append(nxt)
                    yield [nxt], None
                    if stop_strings:
                        acc_text = self.tok.decode_raw(generated)
                        if any(s in acc_text for s in stop_strings):
                            finish_reason = "stop"
                            break
                    action = loop_det.feed(nxt)
                    if action == "stop":
                        print(f"[Qwen4MAX] Repetition circuit breaker stopped slot {slot_id} (pos={slot_pos}).", flush=True)
                        finish_reason = "stop"
                        break
                    if action == "close_think":
                        print(f"[Qwen4MAX] Think-loop breaker injecting </think> on slot {slot_id} (pos={slot_pos}).", flush=True)
                        if think_end_id is not None and len(generated) < max_tokens:
                            with self.lock:
                                dec.bind_slot(slot_id)
                                dec.step(nxt, return_logits=False, sync_mtp=False)
                                slot_pos = dec.pos
                            generated.append(think_end_id)
                            recent.append(think_end_id)
                            yield [think_end_id], None
                            cur_tok = think_end_id
                            time.sleep(0)
                            continue
                        finish_reason = "stop"
                        break
                    cur_tok = nxt
                    time.sleep(0)
                else:
                    if len(generated) < max_tokens:
                        finish_reason = "stop"
            else:
                while len(generated) < max_tokens and slot_pos + 4 < dec.max_seq:
                    if cancel_check is not None and cancel_check():
                        raise _RequestCancelled()
                    rem = max_tokens - len(generated)
                    if rem <= 1:
                        with self.lock:
                            dec.bind_slot(slot_id)
                            logits = dec.step(cur_tok, return_logits=True, sync_mtp=True)
                            slot_pos = dec.pos
                            slot_kv_cap = dec.kv_cap
                        assert logits is not None
                        nxt = dec.sample_logits(
                            logits,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            recent_tokens=recent,
                            repeat_penalty=repeat_penalty,
                            presence_penalty=presence_penalty,
                            rng=rng,
                        )
                        if nxt in eos_ids:
                            finish_reason = "stop"
                        else:
                            generated.append(nxt)
                            recent.append(nxt)
                            yield [nxt], None
                        break

                    with self.lock:
                        dec.bind_slot(slot_id)
                        emitted, n_acc = dec.mtp_step_cycle(
                            cur_tok,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            top_k=top_k,
                            min_p=min_p,
                            recent_tokens=recent,
                            repeat_penalty=repeat_penalty,
                            presence_penalty=presence_penalty,
                        )
                        slot_pos = dec.pos
                        slot_kv_cap = dec.kv_cap
                    draft_total += 2
                    draft_acc += n_acc
                    cycles += 1

                    batch_out: list[int] = []
                    hit_stop = False
                    loop_action: str | None = None
                    for t_id in emitted:
                        if t_id in eos_ids:
                            hit_stop = True
                            finish_reason = "stop"
                            break
                        if len(generated) >= max_tokens:
                            hit_stop = True
                            finish_reason = "length"
                            break
                        generated.append(t_id)
                        recent.append(t_id)
                        batch_out.append(t_id)
                        act = loop_det.feed(t_id)
                        if act == "stop":
                            print(f"[Qwen4MAX] Repetition circuit breaker stopped slot {slot_id} (pos={slot_pos}).", flush=True)
                            hit_stop = True
                            finish_reason = "stop"
                            break
                        if act == "close_think":
                            loop_action = "close_think"
                    if batch_out:
                        yield batch_out, None
                    if hit_stop:
                        break
                    if stop_strings:
                        acc_text = self.tok.decode_raw(generated)
                        if any(s in acc_text for s in stop_strings):
                            finish_reason = "stop"
                            break
                    if loop_action == "close_think":
                        print(f"[Qwen4MAX] Think-loop breaker injecting </think> on slot {slot_id} (pos={slot_pos}).", flush=True)
                        if think_end_id is not None and len(generated) < max_tokens:
                            with self.lock:
                                dec.bind_slot(slot_id)
                                dec.step(emitted[-1], return_logits=False, sync_mtp=True)
                                slot_pos = dec.pos
                            generated.append(think_end_id)
                            recent.append(think_end_id)
                            yield [think_end_id], None
                            cur_tok = think_end_id
                            time.sleep(0)
                            continue
                        finish_reason = "stop"
                        break
                    cur_tok = emitted[-1]
                    time.sleep(0)

            with self.lock:
                dec.bind_slot(slot_id)
                dec.dev.synchronize()
                slot_kv_cap = dec.kv_cap
            t_gen = time.perf_counter() - t_gen0
            n_pred = max(0, len(generated) - 1)
            stats = {
                "slot": slot_id,
                "finish_reason": finish_reason,
                "prompt_n": len(prompt_ids),
                "prompt_cached_n": cache_info["cached_tokens"],
                "prompt_prefilled_n": cache_info["prefilled_tokens"],
                "cache_hit_type": cache_info["hit_type"],
                "kv_cap": slot_kv_cap,
                "prompt_ms": round(t_pre * 1e3, 2),
                "prompt_per_second": round(cache_info["prefilled_tokens"] / max(1e-6, t_pre), 2),
                "predicted_n": len(generated),
                "predicted_ms": round(t_gen * 1e3, 2),
                "predicted_per_second": round(n_pred / max(1e-6, t_gen), 2) if n_pred > 0 else 0.0,
                "draft_n": draft_total,
                "draft_n_accepted": draft_acc,
                "mtp_cycles": cycles,
            }
            self.last_stats = stats
            yield [], stats
        except _RequestCancelled:
            print(f"[Qwen4MAX] Client disconnected; cancelling request on slot {slot_id}.", flush=True)
            with self.lock:
                if self.dec is dec:
                    dec.bind_slot(slot_id)
                    dec.dev.synchronize()
                    if not prefill_done:
                        dec.reset_state(shrink_kv=False)
            raise
        finally:
            with self.slot_cond:
                if self.dec is dec:
                    dec.release_slot(slot_id)
                self.slot_cond.notify_all()


def make_handler(engine: Qwen4EngineServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/health":
                dec = engine.dec
                if dec is None:
                    self._send_json(200, {
                        "status": "ok",
                        "loaded": False,
                        "model": engine.model_id,
                        "num_slots": engine.num_slots,
                        "max_seq": engine.max_seq,
                        "last_timings": engine.last_stats,
                    })
                    return
                self._send_json(200, {
                    "status": "ok",
                    "loaded": True,
                    "model": engine.model_id,
                    "num_slots": dec.num_slots,
                    "mtp_enabled": dec.enable_mtp,
                    "vision_enabled": dec.has_vision,
                    "max_seq": dec.max_seq,
                    "kv_cap": dec.kv_cap,
                    "mef_cache_hit": dec.mef_cache_hit,
                    "graph_compile_s": round(dec.graph_compile_s, 2),
                    "prefix_cache": engine.enable_prefix_cache,
                    "free_vram_gb": round(dec.dev.stats["free_memory"] / 1e9, 2),
                    "last_timings": engine.last_stats,
                })
                return
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "modular-max-mojo",
                        "status": {"value": "loaded" if engine.loaded else "unloaded"},
                    }],
                })
                return
            if path == "/slots":
                dec = engine.dec
                if dec is None:
                    self._send_json(200, {"loaded": False, "num_slots": engine.num_slots, "slots": []})
                    return
                with engine.lock:
                    slots = dec.slot_stats()
                    free_gb = round(dec.dev.stats["free_memory"] / 1e9, 2)
                self._send_json(200, {"loaded": True, "num_slots": dec.num_slots, "free_vram_gb": free_gb, "slots": slots})
                return
            self._send_json(404, {"error": f"Unknown path {path}"})

        def _handle_cache_op(self, save: bool, body: dict[str, Any]) -> None:
            slot_id = int(body.get("slot", 0))
            filename = str(body.get("filename", ""))
            try:
                target = resolve_snapshot_path(engine.cache_dir, filename)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not save and not target.is_file():
                self._send_json(404, {"error": f"Snapshot not found: {target.name}"})
                return

            dec = engine.ensure_loaded()
            if not (0 <= slot_id < dec.num_slots):
                self._send_json(400, {"error": f"Invalid slot={slot_id} (num_slots={dec.num_slots})"})
                return
            with engine.slot_cond:
                if engine.dec is not dec or dec.slots[slot_id].in_use:
                    self._send_json(409, {"error": f"Slot {slot_id} is currently in use"})
                    return
                dec.slots[slot_id].in_use = True
            try:
                with engine.lock:
                    info = dec.save_snapshot_to_disk(target, slot_id=slot_id) if save else dec.load_snapshot_from_disk(target, slot_id=slot_id)
                self._send_json(200, {"ok": True, "filename": target.name, **info})
            finally:
                with engine.slot_cond:
                    if engine.dec is dec:
                        dec.slots[slot_id].in_use = False
                    engine.slot_cond.notify_all()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if path == "/models/unload":
                wait_flag = str(qs.get("wait", [body.get("wait", "1")])[0]).lower() not in ("0", "false", "no")
                try:
                    res = engine.unload_model(wait=wait_flag)
                    self._send_json(200, {"model": engine.model_id, **res})
                except RuntimeError as exc:
                    self._send_json(409, {"error": str(exc)})
                except TimeoutError as exc:
                    self._send_json(504, {"error": str(exc)})
                return

            if path == "/models/load":
                dec = engine.ensure_loaded()
                self._send_json(200, {
                    "status": "loaded",
                    "model": engine.model_id,
                    "mef_cache_hit": dec.mef_cache_hit,
                    "free_vram_gb": round(dec.dev.stats["free_memory"] / 1e9, 2),
                })
                return

            if path == "/v1/cache/save":
                self._handle_cache_op(save=True, body=body)
                return
            if path == "/v1/cache/load":
                self._handle_cache_op(save=False, body=body)
                return

            if path == "/slots/reset":
                raw_slot = body.get("slot")
                slot_id = int(raw_slot) if raw_slot is not None else None
                shrink_kv = bool(body.get("shrink_kv", True))
                dec = engine.dec
                if dec is None:
                    self._send_json(200, {"loaded": False, "reset": [], "skipped_in_use": []})
                    return
                try:
                    with engine.slot_cond:
                        with engine.lock:
                            res = dec.reset_slots(slot_id=slot_id, shrink_kv=shrink_kv)
                    self._send_json(200, {"loaded": True, **res})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            is_chat = path == "/v1/chat/completions"
            if not is_chat and path != "/v1/completions":
                self._send_json(404, {"error": f"Unknown path {path}"})
                return

            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
            sp = parse_sampling_params(body)
            temperature = sp["temperature"]
            top_p = sp["top_p"]
            top_k = sp["top_k"]
            min_p = sp["min_p"]
            repeat_penalty = sp["repeat_penalty"]
            presence_penalty = sp["presence_penalty"]
            seed = sp["seed"]
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))
            stop = body.get("stop")
            stop_strings = [stop] if isinstance(stop, str) else (list(stop) if isinstance(stop, list) else [])

            tools: list[dict[str, Any]] | None = body.get("tools") or None
            tool_choice = body.get("tool_choice")
            if tool_choice == "none":
                tools = None
            elif isinstance(tool_choice, dict) and tools:
                fn_req = (tool_choice.get("function") or {}).get("name")
                if fn_req:
                    filtered = [
                        t for t in tools
                        if ((t.get("function") or {}).get("name") or t.get("name")) == fn_req
                    ]
                    if filtered:
                        tools = filtered

            effort = "off"
            images: list[Image.Image] = []
            if is_chat:
                messages = body.get("messages", [])
                try:
                    images = extract_ordered_images(messages)
                except Exception as exc:
                    self._send_json(400, {"error": f"Failed to decode image input: {exc}"})
                    return
                if images and not engine.ensure_loaded().has_vision:
                    self._send_json(400, {"error": "Vision input provided, but server has no mmproj loaded"})
                    return
                chat_kw = body.get("chat_template_kwargs") or {}
                enable_thinking = body.get("enable_thinking", chat_kw.get("enable_thinking", None))
                reasoning_effort = (
                    body.get("reasoning_effort")
                    or body.get("reasoningEffort")
                    or chat_kw.get("reasoning_effort")
                )
                effort = resolve_reasoning_effort(enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
                prompt_str = engine.tok.format_chat(
                    messages,
                    tools=tools,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
            else:
                prompt_str = str(body.get("prompt", ""))

            prompt_ids = engine.tok.encode(prompt_str)
            if not prompt_ids:
                self._send_json(400, {"error": "Empty prompt"})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}" if is_chat else f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            gen_iter = engine.stream_tokens(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
                seed=seed,
                stop_strings=stop_strings,
                images=images or None,
                formatted_prompt=prompt_str if images else None,
                start_in_think=(is_chat and effort != "off"),
                cancel_check=lambda: _is_socket_disconnected(self.connection),
            )

            if not stream:
                all_ids: list[int] = []
                final_stats: dict[str, Any] = {}
                try:
                    for chunk_ids, stats in gen_iter:
                        all_ids.extend(chunk_ids)
                        if stats is not None:
                            final_stats = stats
                except (_RequestCancelled, BrokenPipeError, ConnectionResetError):
                    return
                except TimeoutError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
                finally:
                    gen_iter.close()

                if is_chat:
                    raw_text = engine.tok.decode_raw(all_ids)
                    for s in stop_strings:
                        if s in raw_text:
                            raw_text = raw_text.split(s, 1)[0]
                    parser = ChatStreamParser(start_in_think=(effort != "off"), tools=tools)
                    evs = parser.feed(raw_text) + parser.flush()
                    reasoning_parts = [e["reasoning_content"] for e in evs if "reasoning_content" in e]
                    content_parts = [e["content"] for e in evs if "content" in e]
                    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
                    if reasoning_parts:
                        msg["reasoning_content"] = "".join(reasoning_parts)
                    if parser.tool_calls_emitted:
                        msg["tool_calls"] = parser.tool_calls_emitted
                        if not msg["content"]:
                            msg["content"] = None
                        finish_reason = "tool_calls"
                    else:
                        finish_reason = final_stats.get("finish_reason", "stop")
                    n_prompt_tok = int(final_stats.get("prompt_n", len(prompt_ids)))
                    resp = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": n_prompt_tok,
                            "completion_tokens": len(all_ids),
                            "total_tokens": n_prompt_tok + len(all_ids),
                        },
                        "timings": final_stats,
                    }
                else:
                    text = engine.tok.decode(all_ids, skip_special_tokens=True)
                    for s in stop_strings:
                        if s in text:
                            text = text.split(s, 1)[0]
                    resp = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "text": text, "finish_reason": final_stats.get("finish_reason", "stop")}],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(all_ids),
                            "total_tokens": len(prompt_ids) + len(all_ids),
                        },
                        "timings": final_stats,
                    }
                self._send_json(200, resp)
                return

            # Streaming SSE response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            all_ids = []
            prev_text = ""
            final_stats = {}
            parser = ChatStreamParser(start_in_think=(effort != "off"), tools=tools) if is_chat else None
            sent_role = False

            def _write_sse(payload: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def _emit_chat_events(evs: list[dict[str, Any]]) -> None:
                nonlocal sent_role
                for ev in evs:
                    delta_obj = dict(ev)
                    if not sent_role:
                        delta_obj["role"] = "assistant"
                        sent_role = True
                    _write_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    })

            stopped_by_str = False
            cancelled = False
            try:
                for chunk_ids, stats in gen_iter:
                    if chunk_ids and not stopped_by_str:
                        all_ids.extend(chunk_ids)
                        cur_text = engine.tok.decode_raw(all_ids) if is_chat else engine.tok.decode(all_ids, skip_special_tokens=True)
                        for s in stop_strings:
                            if s in cur_text:
                                cur_text = cur_text.split(s, 1)[0]
                                stopped_by_str = True
                                break
                        delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if delta:
                            if parser is not None:
                                _emit_chat_events(parser.feed(delta))
                            else:
                                _write_sse({
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": engine.model_id,
                                    "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                })
                    if stats is not None:
                        final_stats = stats
            except (_RequestCancelled, BrokenPipeError, ConnectionResetError):
                cancelled = True
            finally:
                gen_iter.close()

            if cancelled:
                return

            try:
                if parser is not None:
                    _emit_chat_events(parser.flush())
                    finish_reason = "tool_calls" if parser.tool_calls_emitted else final_stats.get("finish_reason", "stop")
                else:
                    finish_reason = final_stats.get("finish_reason", "stop")

                done_ev: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": finish_reason}],
                    "timings": final_stats,
                }
                if include_usage:
                    n_prompt_tok = int(final_stats.get("prompt_n", len(prompt_ids)))
                    done_ev["usage"] = {
                        "prompt_tokens": n_prompt_tok,
                        "completion_tokens": len(all_ids),
                        "total_tokens": n_prompt_tok + len(all_ids),
                    }
                _write_sse(done_ev)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    return Handler


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _GPUHeldError(RuntimeError):
    """Raised when GPU is temporarily held by an external media service."""


class SupervisorServer:
    """Lightweight CPU HTTP proxy that supervises the GPU worker subprocess for clean ROCm unload/reload."""

    def __init__(
        self,
        model_id: str,
        num_slots: int,
        max_seq: int,
        worker_cmd_fn: Callable[[int], list[str]],
        startup_timeout: float = 600.0,
        load_on_start: bool = True,
    ):
        self.model_id = model_id
        self.num_slots = num_slots
        self.max_seq = max_seq
        self.worker_cmd_fn = worker_cmd_fn
        self.startup_timeout = startup_timeout
        self.lifecycle_lock = threading.Lock()
        self.cond = threading.Condition()
        self._proc: subprocess.Popen[bytes] | None = None
        self._worker_port = 0
        self._worker_ready = False
        self._unloading = False
        self._in_flight = 0
        self._hold_until = 0.0
        self._hold_reason = ""
        self.last_stats: dict[str, Any] = {}
        if load_on_start:
            self.ensure_worker()

    def _is_held_locked(self) -> bool:
        if self._hold_until <= 0.0:
            return False
        if time.monotonic() >= self._hold_until:
            self._hold_until = 0.0
            self._hold_reason = ""
            return False
        return True

    @property
    def is_held(self) -> bool:
        with self.cond:
            return self._is_held_locked()

    @property
    def hold_remaining_s(self) -> float:
        with self.cond:
            if not self._is_held_locked():
                return 0.0
            return max(0.0, self._hold_until - time.monotonic())

    def release_hold(self) -> dict[str, Any]:
        with self.cond:
            was_held = self._is_held_locked()
            reason = self._hold_reason
            self._hold_until = 0.0
            self._hold_reason = ""
            self.cond.notify_all()
            if was_held:
                print(f"[Qwen4MAX Supervisor] Released GPU hold ({reason or 'external'}).", flush=True)
            return {"status": "released", "was_held": was_held, "reason": reason}

    @property
    def loaded(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None and self._worker_ready

    def _terminate_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    def shutdown(self) -> None:
        with self.lifecycle_lock:
            proc = self._proc
            with self.cond:
                self._worker_ready = False
                self._worker_port = 0
                self._proc = None
                self._hold_until = 0.0
                self._hold_reason = ""
                self.cond.notify_all()
            self._terminate_proc(proc)

    def ensure_worker(self) -> int:
        if self.loaded:
            return self._worker_port
        with self.lifecycle_lock:
            if self.loaded:
                return self._worker_port
            with self.cond:
                if self._is_held_locked():
                    rem = max(0.0, self._hold_until - time.monotonic())
                    raise _GPUHeldError(f"GPU held by {self._hold_reason or 'external'} ({rem:.1f}s remaining)")
            if self._proc is not None:
                self._terminate_proc(self._proc)
                self._proc = None
                self._worker_port = 0
                self._worker_ready = False

            port = _pick_free_port()
            cmd = self.worker_cmd_fn(port)
            env = os.environ.copy()
            env.pop("__PYVENV_LAUNCHER__", None)
            env.pop("PYTHONHOME", None)
            print(f"[Qwen4MAX Supervisor] Spawning GPU worker on 127.0.0.1:{port}...", flush=True)
            proc = subprocess.Popen(cmd, env=env)
            deadline = time.monotonic() + self.startup_timeout
            ready_ok = False
            try:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"GPU worker exited early with code {proc.returncode}")
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                        conn.request("GET", "/health")
                        resp = conn.getresponse()
                        body = resp.read()
                        conn.close()
                        if resp.status == 200:
                            data = json.loads(body.decode("utf-8"))
                            if data.get("loaded", True):
                                ready_ok = True
                                break
                    except Exception:
                        pass
                    time.sleep(0.5)
                if not ready_ok:
                    raise TimeoutError(f"GPU worker did not become healthy within {self.startup_timeout}s")
            except Exception:
                self._terminate_proc(proc)
                raise

            with self.cond:
                self._proc = proc
                self._worker_port = port
                self._worker_ready = True
                self._unloading = False
                self.cond.notify_all()
            return port

    def unload_worker(
        self,
        wait: bool = True,
        timeout: float = 25.0,
        hold_s: float = 0.0,
        reason: str = "",
    ) -> dict[str, Any]:
        with self.lifecycle_lock:
            with self.cond:
                if self._proc is None or self._proc.poll() is not None:
                    self._proc = None
                    self._worker_port = 0
                    self._worker_ready = False
                    if hold_s > 0.0:
                        self._hold_until = max(self._hold_until, time.monotonic() + min(float(hold_s), 1800.0))
                        self._hold_reason = reason or self._hold_reason or "external"
                    held = self._is_held_locked()
                    rem = max(0.0, self._hold_until - time.monotonic()) if held else 0.0
                    return {"status": "unloaded", "already_unloaded": True, "held": held, "hold_remaining_s": round(rem, 1)}
                if not wait and self._in_flight > 0:
                    raise RuntimeError("Active request in flight")
                self._unloading = True
                deadline = time.monotonic() + timeout
                while self._in_flight > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self._unloading = False
                        self.cond.notify_all()
                        raise TimeoutError("Timed out waiting for active requests before unload")
                    self.cond.wait(timeout=min(0.5, rem))
                proc = self._proc
                self._worker_ready = False
            self._terminate_proc(proc)
            with self.cond:
                self._proc = None
                self._worker_port = 0
                self._worker_ready = False
                self._unloading = False
                if hold_s > 0.0:
                    self._hold_until = max(self._hold_until, time.monotonic() + min(float(hold_s), 1800.0))
                    self._hold_reason = reason or self._hold_reason or "external"
                held = self._is_held_locked()
                rem = max(0.0, self._hold_until - time.monotonic()) if held else 0.0
                self.cond.notify_all()
            print(f"[Qwen4MAX Supervisor] Terminated GPU worker for '{self.model_id}' (held={held}).", flush=True)
            return {"status": "unloaded", "already_unloaded": False, "held": held, "hold_remaining_s": round(rem, 1)}

    def begin_request(self, timeout: float = 600.0, cancel_check: Callable[[], bool] | None = None) -> int:
        deadline = time.monotonic() + timeout
        while True:
            with self.cond:
                while self._is_held_locked() or self._unloading:
                    if cancel_check is not None and cancel_check():
                        raise _RequestCancelled()
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("Server GPU hold or unload timed out")
                    wait_s = min(0.25, rem)
                    if self._hold_until > 0.0:
                        wait_s = min(wait_s, max(0.01, self._hold_until - time.monotonic()))
                    self.cond.wait(timeout=wait_s)
            if cancel_check is not None and cancel_check():
                raise _RequestCancelled()
            try:
                port = self.ensure_worker()
            except _GPUHeldError:
                continue
            with self.cond:
                if self._is_held_locked() or self._unloading:
                    continue
                if self._proc is None or self._proc.poll() is not None or not self._worker_ready:
                    self._worker_ready = False
                    continue
                self._in_flight += 1
                return self._worker_port

    def begin_if_loaded(self) -> int | None:
        with self.cond:
            if not self.loaded or self._unloading:
                return None
            self._in_flight += 1
            return self._worker_port

    def end_request(self) -> None:
        with self.cond:
            self._in_flight = max(0, self._in_flight - 1)
            self.cond.notify_all()


def make_supervisor_handler(sup: SupervisorServer):
    class ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _proxy(self, method: str, port: int, raw_body: bytes | None = None) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            stop_watch = threading.Event()
            client_sock = self.connection

            def _abort_upstream() -> None:
                s = conn.sock
                if s is not None:
                    try:
                        s.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        s.close()
                    except OSError:
                        pass

            def _watch_client() -> None:
                while not stop_watch.wait(0.2):
                    if _is_socket_disconnected(client_sock):
                        _abort_upstream()
                        break

            try:
                headers: dict[str, str] = {}
                if raw_body is not None:
                    headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
                    headers["Content-Length"] = str(len(raw_body))
                conn.request(method, self.path, body=raw_body, headers=headers)
                threading.Thread(target=_watch_client, daemon=True, name="qwen4-proxy-abort").start()
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/json"
                if "text/event-stream" in ctype.lower():
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        line = resp.fp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                    self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError, OSError):
                if _is_socket_disconnected(client_sock):
                    _abort_upstream()
                    return
                raise
            finally:
                stop_watch.set()
                conn.close()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": sup.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "modular-max-mojo",
                        "status": {"value": "loaded" if sup.loaded else "unloaded"},
                    }],
                })
                return
            if path == "/health":
                port = sup.begin_if_loaded()
                if port is None:
                    self._send_json(200, {
                        "status": "ok",
                        "loaded": False,
                        "model": sup.model_id,
                        "num_slots": sup.num_slots,
                        "max_seq": sup.max_seq,
                        "held": sup.is_held,
                        "hold_remaining_s": round(sup.hold_remaining_s, 1),
                    })
                    return
                try:
                    self._proxy("GET", port)
                except Exception:
                    self._send_json(200, {"status": "ok", "loaded": False, "model": sup.model_id})
                finally:
                    sup.end_request()
                return
            if path == "/slots":
                port = sup.begin_if_loaded()
                if port is None:
                    self._send_json(200, {"loaded": False, "num_slots": sup.num_slots, "slots": []})
                    return
                try:
                    self._proxy("GET", port)
                finally:
                    sup.end_request()
                return
            self._send_json(404, {"error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""

            if path == "/models/unload":
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                wait_flag = str(qs.get("wait", [body.get("wait", "1")])[0]).lower() not in ("0", "false", "no")
                hold_s_raw = qs.get("hold_s", [body.get("hold_s")])[0]
                if hold_s_raw is not None:
                    hold_s = max(0.0, float(hold_s_raw))
                else:
                    hold_raw = qs.get("hold", [body.get("hold")])[0]
                    hold_s = 600.0 if (hold_raw is not None and str(hold_raw).lower() in ("1", "true", "yes")) else 0.0
                reason = str(qs.get("reason", [body.get("reason", "")])[0] or "")
                try:
                    res = sup.unload_worker(wait=wait_flag, hold_s=hold_s, reason=reason)
                    self._send_json(200, {"model": sup.model_id, **res})
                except RuntimeError as exc:
                    self._send_json(409, {"error": str(exc)})
                except TimeoutError as exc:
                    self._send_json(504, {"error": str(exc)})
                return

            if path == "/models/release":
                res = sup.release_hold()
                self._send_json(200, {"model": sup.model_id, **res})
                return

            if path == "/models/load":
                try:
                    port = sup.ensure_worker()
                except _GPUHeldError as exc:
                    self._send_json(409, {"error": str(exc)})
                    return
                port_guard = sup.begin_if_loaded()
                if port_guard is not None:
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port_guard, timeout=10.0)
                        conn.request("GET", "/health")
                        hdata = json.loads(conn.getresponse().read().decode("utf-8"))
                        conn.close()
                    finally:
                        sup.end_request()
                else:
                    hdata = {}
                self._send_json(200, {"status": "loaded", "model": sup.model_id, **hdata})
                return

            if path in ("/v1/chat/completions", "/v1/completions", "/v1/cache/save", "/v1/cache/load"):
                try:
                    port = sup.begin_request(cancel_check=lambda: _is_socket_disconnected(self.connection))
                except _RequestCancelled:
                    return
                except Exception as exc:
                    self._send_json(503, {"error": f"Failed to start worker: {exc}"})
                    return
                try:
                    self._proxy("POST", port, raw_body=raw_body)
                finally:
                    sup.end_request()
                return

            if path == "/slots/reset":
                port = sup.begin_if_loaded()
                if port is None:
                    self._send_json(200, {"loaded": False, "reset": [], "skipped_in_use": []})
                    return
                try:
                    self._proxy("POST", port, raw_body=raw_body)
                finally:
                    sup.end_request()
                return

            self._send_json(404, {"error": f"Unknown path {path}"})

    return ProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Modular MAX + Mojo OpenAI HTTP Server (512K-1M Context)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--max-seq", type=int, default=524_288)
    ap.add_argument("--initial-kv-cap", type=int, default=4096)
    ap.add_argument("--mef-cache-dir", default=DEFAULT_MEF_DIR)
    ap.add_argument("--no-mef-cache", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--num-slots", type=int, default=4, help="Number of concurrent dynamic KV slots (default: 4).")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Directory for /v1/cache/save and load snapshots.")
    ap.add_argument("--mmproj", default=None, help="Path to vision mmproj GGUF (auto-detected next to shards if present).")
    ap.add_argument("--no-vision", action="store_true", help="Disable multimodal vision encoder even if mmproj-BF16.gguf exists.")
    ap.add_argument("--worker", action="store_true", help="Run directly as GPU worker process (used by SupervisorServer).")
    ap.add_argument("--no-supervisor", action="store_true", help="Run in-process without supervisor subprocess wrapper.")
    ap.add_argument("--lazy-load", action="store_true", help="Start HTTP listener unloaded and load worker on demand.")
    ap.add_argument(
        "--shards",
        nargs="+",
        default=_default_shards_from_env(),
        help="Path(s) to Qwen4 GGUF shard file(s), or set QWEN4_GGUF_SHARDS (colon-separated).",
    )
    args = ap.parse_args()
    if not args.shards:
        ap.error("Provide GGUF shard path(s) via --shards or QWEN4_GGUF_SHARDS.")

    mef_dir = None if args.no_mef_cache else args.mef_cache_dir
    mmproj_path = resolve_mmproj_path(args.shards, mmproj=args.mmproj, no_vision=args.no_vision)

    if args.worker or args.no_supervisor:
        engine = Qwen4EngineServer(
            args.shards,
            model_id=args.model_id,
            max_seq=args.max_seq,
            initial_kv_cap=args.initial_kv_cap,
            enable_mtp=not args.no_mtp,
            enable_prefix_cache=not args.no_prefix_cache,
            mef_cache_dir=mef_dir,
            mmproj_path=mmproj_path,
            num_slots=args.num_slots,
            cache_dir=args.cache_dir,
        )
        server = _ReuseThreadingHTTPServer((args.host, args.port), make_handler(engine))
        assert engine.dec is not None
        print(
            f"[Qwen4MAX Worker] Listening on http://{args.host}:{args.port} "
            f"(model={engine.model_id}, slots={engine.num_slots}, max_seq={args.max_seq:,}, kv_cap={engine.dec.kv_cap:,}, "
            f"MTP={not args.no_mtp}, vision={engine.dec.has_vision}, prefix_cache={not args.no_prefix_cache}, mef_cache={engine.dec.mef_cache_hit})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    def _build_worker_cmd(worker_port: int) -> list[str]:
        venv_py = Path(sys.prefix) / "bin" / "python"
        py_exe = str(venv_py) if venv_py.exists() else sys.executable
        cmd = [
            py_exe, "-m", "modular_lab.models.qwen4.server",
            "--worker",
            "--host", "127.0.0.1",
            "--port", str(worker_port),
            "--model-id", str(args.model_id),
            "--max-seq", str(args.max_seq),
            "--initial-kv-cap", str(args.initial_kv_cap),
            "--num-slots", str(args.num_slots),
            "--cache-dir", str(args.cache_dir or ""),
        ]
        if mef_dir is None:
            cmd.append("--no-mef-cache")
        else:
            cmd.extend(["--mef-cache-dir", str(mef_dir)])
        if args.no_mtp:
            cmd.append("--no-mtp")
        if args.no_prefix_cache:
            cmd.append("--no-prefix-cache")
        if args.no_vision:
            cmd.append("--no-vision")
        elif mmproj_path:
            cmd.extend(["--mmproj", str(mmproj_path)])
        cmd.append("--shards")
        cmd.extend(args.shards)
        return cmd

    sup = SupervisorServer(
        model_id=args.model_id,
        num_slots=args.num_slots,
        max_seq=args.max_seq,
        worker_cmd_fn=_build_worker_cmd,
        load_on_start=not args.lazy_load,
    )
    atexit.register(sup.shutdown)

    def _on_sig(_signum: int, _frame: Any) -> None:
        sup.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sig)
    server = _ReuseThreadingHTTPServer((args.host, args.port), make_supervisor_handler(sup))
    print(
        f"[Qwen4MAX Supervisor] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_id}, slots={args.num_slots}, loaded={sup.loaded})",
        flush=True,
    )
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        sup.shutdown()


if __name__ == "__main__":
    main()

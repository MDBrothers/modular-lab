"""OpenAI-compatible HTTP Server for Qwen4-35B-A3B on Modular MAX 27.1 + Mojo 1.4 + Layer-40 MTP.

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/completions        (supports stream=false & SSE stream=true)
  - POST /v1/chat/completions   (supports Qwen4 ChatML, enable_thinking, stream=false & SSE stream=true)

Usage:
  qwen4-serve --shards /path/to/Qwen4-35B-A3B-00001-of-00002.gguf /path/to/Qwen4-35B-A3B-00002-of-00002.gguf \
      --host 127.0.0.1 --port 8090 --max-seq 524288

  # Or set QWEN4_GGUF_SHARDS="shard1.gguf:shard2.gguf"
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import numpy as np

from .decoder import Qwen4MAXDecoder
from .gguf_tokenizer import Qwen4GGUFTokenizer

MODEL_ID = "qwen4-35b-a3b-max-mojo"


def _default_shards_from_env() -> list[str]:
    raw = os.environ.get("QWEN4_GGUF_SHARDS", "").strip()
    return [s for s in raw.split(":") if s] if raw else []


def _sample_token(logits: np.ndarray, temperature: float, top_p: float) -> int:
    if temperature <= 1e-5:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temperature
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cdf = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(cdf, top_p)) + 1
        keep = order[:cutoff]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        return int(np.random.choice(keep, p=p_keep))
    return int(np.random.choice(len(probs), p=probs))


class Qwen4EngineServer:
    def __init__(
        self,
        shards: list[str],
        max_seq: int = 524_288,
        initial_kv_cap: int = 4096,
        enable_mtp: bool = True,
        enable_prefix_cache: bool = True,
    ):
        self.dec = Qwen4MAXDecoder(
            shards,
            max_seq=max_seq,
            warm_ple=True,
            enable_mtp=enable_mtp,
            initial_kv_cap=initial_kv_cap,
        )
        self.tok = Qwen4GGUFTokenizer(self.dec.loader)
        self.enable_prefix_cache = enable_prefix_cache
        self.lock = threading.Lock()
        self.last_stats: dict[str, Any] = {}

    def stream_tokens(
        self,
        prompt_ids: list[int],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop_strings: list[str] | None = None,
    ) -> Iterator[tuple[list[int], dict[str, Any] | None]]:
        """Yields batches of newly committed token IDs (1..3 per MTP cycle) and final stats."""
        # Layer-40 MTP now supports BOTH exact greedy (temp=0) AND exact rejection sampling (temp>0)!
        use_mtp = self.dec.enable_mtp and max_tokens >= 2
        eos_ids = self.tok.eos_ids
        stop_strings = stop_strings or []
        rng = np.random.default_rng()

        with self.lock:
            t_pre0 = time.perf_counter()
            if self.enable_prefix_cache:
                logits0, cache_info = self.dec.prefill_cached(prompt_ids, sync_mtp=use_mtp)
            else:
                self.dec.reset_state(shrink_kv=False)
                logits0 = self.dec.prefill(prompt_ids, sync_mtp=use_mtp)
                cache_info = {
                    "hit_type": "disabled",
                    "cached_tokens": 0,
                    "prefilled_tokens": len(prompt_ids),
                    "total_prompt_tokens": len(prompt_ids),
                }
            self.dec.dev.synchronize()
            t_pre = time.perf_counter() - t_pre0

            first_tok = _sample_token(logits0, temperature, top_p)
            generated: list[int] = []
            draft_total = 0
            draft_acc = 0
            cycles = 0

            if first_tok not in eos_ids:
                generated.append(first_tok)
                yield [first_tok], None
            else:
                stats = {
                    "prompt_n": len(prompt_ids),
                    "prompt_cached_n": cache_info["cached_tokens"],
                    "prompt_prefilled_n": cache_info["prefilled_tokens"],
                    "cache_hit_type": cache_info["hit_type"],
                    "kv_cap": self.dec.kv_cap,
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
            acc_text = self.tok.decode(generated, skip_special_tokens=True)

            if not use_mtp:
                while len(generated) < max_tokens and self.dec.pos + 2 < self.dec.max_seq:
                    logits = self.dec.step(cur_tok, return_logits=True, sync_mtp=False)
                    assert logits is not None
                    nxt = _sample_token(logits, temperature, top_p)
                    if nxt in eos_ids:
                        break
                    generated.append(nxt)
                    cur_tok = nxt
                    yield [nxt], None
                    if stop_strings:
                        acc_text = self.tok.decode(generated, skip_special_tokens=True)
                        if any(s in acc_text for s in stop_strings):
                            break
            else:
                while len(generated) < max_tokens and self.dec.pos + 4 < self.dec.max_seq:
                    rem = max_tokens - len(generated)
                    if rem <= 1:
                        logits = self.dec.step(cur_tok, return_logits=True, sync_mtp=True)
                        assert logits is not None
                        nxt = _sample_token(logits, temperature, top_p)
                        if nxt not in eos_ids:
                            generated.append(nxt)
                            yield [nxt], None
                        break

                    emitted, n_acc = self.dec.mtp_step_cycle(
                        cur_tok, temperature=temperature, top_p=top_p, rng=rng
                    )
                    draft_total += 2
                    draft_acc += n_acc
                    cycles += 1

                    batch_out: list[int] = []
                    hit_stop = False
                    for t_id in emitted:
                        if len(generated) >= max_tokens or t_id in eos_ids:
                            hit_stop = True
                            break
                        generated.append(t_id)
                        batch_out.append(t_id)
                    if batch_out:
                        yield batch_out, None
                    if hit_stop:
                        break
                    if stop_strings:
                        acc_text = self.tok.decode(generated, skip_special_tokens=True)
                        if any(s in acc_text for s in stop_strings):
                            break
                    cur_tok = emitted[-1]

            self.dec.dev.synchronize()
            t_gen = time.perf_counter() - t_gen0
            n_pred = max(0, len(generated) - 1)
            stats = {
                "prompt_n": len(prompt_ids),
                "prompt_cached_n": cache_info["cached_tokens"],
                "prompt_prefilled_n": cache_info["prefilled_tokens"],
                "cache_hit_type": cache_info["hit_type"],
                "kv_cap": self.dec.kv_cap,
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
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "mtp_enabled": engine.dec.enable_mtp,
                    "max_seq": engine.dec.max_seq,
                    "kv_cap": engine.dec.kv_cap,
                    "prefix_cache": engine.enable_prefix_cache,
                    "free_vram_gb": round(engine.dec.dev.stats["free_memory"] / 1e9, 2),
                    "last_timings": engine.last_stats,
                })
                return
            if self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "modular-max-mojo",
                    }],
                })
                return
            self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            is_chat = self.path == "/v1/chat/completions"
            if not is_chat and self.path != "/v1/completions":
                self._send_json(404, {"error": f"Unknown path {self.path}"})
                return

            max_tokens = int(body.get("max_tokens", 128))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            stream = bool(body.get("stream", False))
            stop = body.get("stop")
            stop_strings = [stop] if isinstance(stop, str) else (list(stop) if isinstance(stop, list) else [])

            if is_chat:
                messages = body.get("messages", [])
                chat_kw = body.get("chat_template_kwargs") or {}
                enable_thinking = bool(body.get("enable_thinking", chat_kw.get("enable_thinking", False)))
                prompt_str = engine.tok.format_chat(messages, enable_thinking=enable_thinking)
            else:
                prompt_str = str(body.get("prompt", ""))

            prompt_ids = engine.tok.encode(prompt_str)
            if not prompt_ids:
                self._send_json(400, {"error": "Empty prompt"})
                return

            req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                all_ids: list[int] = []
                final_stats: dict[str, Any] = {}
                for chunk_ids, stats in engine.stream_tokens(prompt_ids, max_tokens, temperature, top_p, stop_strings):
                    all_ids.extend(chunk_ids)
                    if stats is not None:
                        final_stats = stats
                text = engine.tok.decode(all_ids, skip_special_tokens=True)
                for s in stop_strings:
                    if s in text:
                        text = text.split(s, 1)[0]
                if is_chat:
                    resp = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(all_ids),
                            "total_tokens": len(prompt_ids) + len(all_ids),
                        },
                        "timings": final_stats,
                    }
                else:
                    resp = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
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
            for chunk_ids, stats in engine.stream_tokens(prompt_ids, max_tokens, temperature, top_p, stop_strings):
                if chunk_ids:
                    all_ids.extend(chunk_ids)
                    cur_text = engine.tok.decode(all_ids, skip_special_tokens=True)
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text
                    if delta:
                        if is_chat:
                            ev = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": MODEL_ID,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }
                        else:
                            ev = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": MODEL_ID,
                                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                            }
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                if stats is not None:
                    final_stats = stats

            done_ev = {
                "id": req_id,
                "object": "chat.completion.chunk" if is_chat else "text_completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": "stop"}],
                "timings": final_stats,
            }
            self.wfile.write(f"data: {json.dumps(done_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Modular MAX + Mojo OpenAI HTTP Server (512K-1M Context)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-seq", type=int, default=524_288)
    ap.add_argument("--initial-kv-cap", type=int, default=4096)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument(
        "--shards",
        nargs="+",
        default=_default_shards_from_env(),
        help="Path(s) to Qwen4 GGUF shard file(s), or set QWEN4_GGUF_SHARDS (colon-separated).",
    )
    args = ap.parse_args()
    if not args.shards:
        ap.error("Provide GGUF shard path(s) via --shards or QWEN4_GGUF_SHARDS.")

    engine = Qwen4EngineServer(
        args.shards,
        max_seq=args.max_seq,
        initial_kv_cap=args.initial_kv_cap,
        enable_mtp=not args.no_mtp,
        enable_prefix_cache=not args.no_prefix_cache,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[Qwen4MAX Server] Listening on http://{args.host}:{args.port} "
        f"(model={MODEL_ID}, max_seq={args.max_seq:,}, kv_cap={engine.dec.kv_cap:,}, "
        f"MTP={not args.no_mtp}, prefix_cache={not args.no_prefix_cache})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

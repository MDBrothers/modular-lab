import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modular_lab.models.qwen4.decoder import IMAGE_PAD_ID, Qwen4MAXDecoder, _compute_mef_fingerprint, select_slot_candidate
from modular_lab.models.qwen4.server import (
    SupervisorServer,
    _pick_free_port,
    _ReuseThreadingHTTPServer,
    make_supervisor_handler,
    resolve_snapshot_path,
)


@dataclass
class _MockSlot:
    slot_id: int
    kv_cap: int = 0
    in_use: bool = False
    last_used: float = 0.0
    has_images: bool = False
    history_tokens: list[int] = field(default_factory=list)
    image_hashes: list[str] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)


class TestSlotsAndSnapshots(unittest.TestCase):
    def test_select_slot_prefix_affinity_and_lru(self):
        # 1) Unallocated slots are chosen before evicting warm idle slots when no prefix matches
        slots = [
            _MockSlot(slot_id=0, kv_cap=4096, last_used=10.0, history_tokens=[1, 2, 3, 4]),
            _MockSlot(slot_id=1, kv_cap=0, last_used=0.0),
            _MockSlot(slot_id=2, kv_cap=4096, last_used=20.0, history_tokens=[100, 101, 102]),
            _MockSlot(slot_id=3, kv_cap=0, last_used=0.0),
        ]
        sid, match = select_slot_candidate(slots, prompt_ids=[50, 51, 52])
        self.assertEqual(sid, 1)
        self.assertEqual(match, 0)

        # 2) Longest matching prefix wins (across history_tokens OR checkpoints)
        slots[1].kv_cap = 4096
        slots[1].last_used = 30.0
        slots[1].checkpoints = [{"tokens": [10, 20, 30, 40, 50]}]
        slots[3].kv_cap = 4096
        slots[3].last_used = 5.0
        slots[3].history_tokens = [10, 20, 30]
        sid, match = select_slot_candidate(slots, prompt_ids=[10, 20, 30, 40, 50, 60])
        self.assertEqual(sid, 1)
        self.assertEqual(match, 5)

        # 3) Multimodal request with pure-text shared prefix reuses matching text checkpoint
        sid_vis, match_vis = select_slot_candidate(slots, prompt_ids=[10, 20, 30, 40, 50, 60], has_images=True)
        self.assertEqual(sid_vis, 1)
        self.assertEqual(match_vis, 5)

        # 4) Busy slots are skipped; when all busy, RuntimeError is raised
        slots[3].in_use = True
        sid_lru, _ = select_slot_candidate(slots, prompt_ids=[99, 98])
        self.assertEqual(sid_lru, 0)
        for s in slots:
            s.in_use = True
        with self.assertRaises(RuntimeError):
            select_slot_candidate(slots, prompt_ids=[1, 2])

    def test_select_slot_multimodal_prefix_affinity(self):
        img = IMAGE_PAD_ID
        slots = [
            _MockSlot(
                0,
                kv_cap=16384,
                last_used=10.0,
                has_images=True,
                history_tokens=[1, img, img, 2, 3],
                image_hashes=["hashA"],
                checkpoints=[{"tokens": [1, img, img, 2], "image_hashes": ["hashA"]}],
            ),
            _MockSlot(1, kv_cap=4096, last_used=2.0),
        ]
        # Matching image hash reuses live multimodal slot 0
        sid, match = select_slot_candidate(
            slots, prompt_ids=[1, img, img, 2, 3, 4], has_images=True, image_hashes=["hashA"]
        )
        self.assertEqual((sid, match), (0, 5))

        # Differing image hash rejects slot 0 and picks LRU slot 1
        sid_miss, match_miss = select_slot_candidate(
            slots, prompt_ids=[1, img, img, 2, 3, 4], has_images=True, image_hashes=["hashB"]
        )
        self.assertEqual((sid_miss, match_miss), (1, 0))

        # Prefix ending mid-image-span cannot match checkpoint
        slots[0].checkpoints = [{"tokens": [1, img], "image_hashes": []}]
        slots[0].history_tokens = [1, img]
        sid_mid, match_mid = select_slot_candidate(
            slots, prompt_ids=[1, img, img, 2], has_images=True, image_hashes=["hashA"]
        )
        self.assertEqual((sid_mid, match_mid), (1, 0))

    def test_snapshot_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = resolve_snapshot_path(td, "session_alpha")
            self.assertEqual(p, Path(td).resolve() / "session_alpha.npz")
            p2 = resolve_snapshot_path(td, "turn-01.npz")
            self.assertEqual(p2.name, "turn-01.npz")

            for bad in ("", "../secret.npz", "/etc/passwd", "sub/file.npz", "a\\b", ".hidden", "bad name"):
                with self.assertRaises(ValueError):
                    resolve_snapshot_path(td, bad)

            with self.assertRaises(ValueError):
                resolve_snapshot_path("", "valid.npz")

    def test_mef_fingerprint_ignores_runtime_code(self):
        class _FakeDev:
            label = "fake"
            architecture_name = "gfx1151"

            def __repr__(self) -> str:
                return "Device(type=gpu,id=0)"

        dev = _FakeDev()
        fp1 = _compute_mef_fingerprint(dev, True, False, 16, 512, has_vision=True)
        fp2 = _compute_mef_fingerprint(dev, True, False, 16, 512, has_vision=False)
        self.assertNotEqual(fp1, fp2)
        fp3 = _compute_mef_fingerprint(dev, True, False, 16, 512, has_vision=True, prefill_wmma_mid_chunk=64)
        self.assertNotEqual(fp1, fp3)
        self.assertEqual(fp1, _compute_mef_fingerprint(dev, True, False, 16, 512, has_vision=True))

    def test_reset_and_shrink_idle_slots(self):
        import time as _time

        class _FakeDecoder:
            reset_slots = Qwen4MAXDecoder.reset_slots
            shrink_idle_slots = Qwen4MAXDecoder.shrink_idle_slots

            def __init__(self):
                now = _time.monotonic()
                self.num_slots = 4
                self._bound_slot_id = 0
                self.slots = [
                    _MockSlot(slot_id=0, kv_cap=262144, in_use=False, last_used=now - 1200.0, has_images=True),
                    _MockSlot(slot_id=1, kv_cap=262144, in_use=False, last_used=now - 30.0, has_images=False),
                    _MockSlot(slot_id=2, kv_cap=262144, in_use=True, last_used=now - 2000.0, has_images=False),
                    _MockSlot(slot_id=3, kv_cap=0, in_use=False, last_used=0.0, has_images=False),
                ]
                self.sync_calls = 0

            def _sync_bound_slot(self):
                self.sync_calls += 1

            def bind_slot(self, sid: int):
                self._bound_slot_id = sid

            def reset_state(self, shrink_kv: bool = True):
                s = self.slots[self._bound_slot_id]
                if shrink_kv:
                    s.kv_cap = 4096
                s.has_images = False

        dec = _FakeDecoder()
        shrunk = dec.shrink_idle_slots(max_idle_s=900.0, min_kv_cap=65536)
        self.assertEqual(shrunk, [0])
        self.assertEqual(dec.slots[0].kv_cap, 4096)
        self.assertEqual(dec.slots[1].kv_cap, 262144)  # recent idle untouched
        self.assertEqual(dec.slots[2].kv_cap, 262144)  # in_use untouched

        res = dec.reset_slots(shrink_kv=True)
        self.assertEqual(res["reset"], [0, 1])
        self.assertEqual(res["skipped_in_use"], [2])
        self.assertEqual(dec.slots[1].kv_cap, 4096)
        self.assertFalse(dec.slots[0].has_images)

    def test_supervisor_lifecycle_sse_and_auto_reload(self):
        dummy_worker = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            b = json.dumps({"status": "ok", "loaded": True, "mef_cache_hit": True}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif self.path == "/slots":
            b = json.dumps({"loaded": True, "num_slots": 4, "slots": []}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode()) if n else {}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("hello ", "world"):
                ev = {"choices": [{"delta": {"content": tok}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(ev)}\\n\\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\\n\\n"); self.wfile.flush()
        else:
            b = json.dumps({"choices": [{"message": {"content": "reloaded-ok"}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""
        sup = SupervisorServer(
            model_id="qwen4-test",
            num_slots=4,
            max_seq=524288,
            worker_cmd_fn=lambda p: [sys.executable, "-c", dummy_worker, str(p)],
            startup_timeout=15.0,
            load_on_start=True,
        )
        proxy_port = _pick_free_port()
        httpd = _ReuseThreadingHTTPServer(("127.0.0.1", proxy_port), make_supervisor_handler(sup))
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            def _get(path):
                with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}{path}", timeout=10) as r:
                    return json.loads(r.read().decode())

            def _post(path, payload):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}{path}",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    return r.read().decode()

            self.assertEqual(_get("/models")["data"][0]["status"]["value"], "loaded")
            pid1 = sup._proc.pid
            sse_raw = _post("/v1/chat/completions", {"stream": True, "messages": []})
            self.assertIn("hello ", sse_raw)
            self.assertIn("data: [DONE]", sse_raw)

            ures = json.loads(_post("/models/unload?wait=1", {}))
            self.assertEqual(ures["status"], "unloaded")
            self.assertEqual(_get("/models")["data"][0]["status"]["value"], "unloaded")
            self.assertFalse(_get("/health")["loaded"])
            self.assertIsNone(sup._proc)

            # Incoming request while unloaded triggers auto-reload
            r2 = json.loads(_post("/v1/chat/completions", {"stream": False, "messages": []}))
            self.assertEqual(r2["choices"][0]["message"]["content"], "reloaded-ok")
            self.assertEqual(_get("/models")["data"][0]["status"]["value"], "loaded")
            self.assertNotEqual(sup._proc.pid, pid1)

            # GPU hold keeps worker unloaded during concurrent requests until /models/release
            ures2 = json.loads(_post("/models/unload?wait=1&hold_s=30&reason=media-mcp", {}))
            self.assertEqual(ures2["status"], "unloaded")
            self.assertTrue(ures2["held"])
            self.assertIsNone(sup._proc)
            h_held = _get("/health")
            self.assertFalse(h_held["loaded"])
            self.assertTrue(h_held["held"])

            result_box = {}

            def _blocked_call():
                result_box["resp"] = json.loads(_post("/v1/chat/completions", {"stream": False, "messages": []}))

            bt = threading.Thread(target=_blocked_call, daemon=True)
            bt.start()
            time.sleep(0.6)
            self.assertIsNone(sup._proc)
            self.assertNotIn("resp", result_box)

            rel = json.loads(_post("/models/release", {}))
            self.assertEqual(rel["status"], "released")
            self.assertTrue(rel["was_held"])
            bt.join(timeout=10.0)
            self.assertEqual(result_box["resp"]["choices"][0]["message"]["content"], "reloaded-ok")
            self.assertTrue(_get("/health")["loaded"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            sup.shutdown()


if __name__ == "__main__":
    unittest.main()

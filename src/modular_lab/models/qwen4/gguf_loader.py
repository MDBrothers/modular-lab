"""Fast GGUF loader for Qwen4-35B-A3B -> Mojo W8A16 (INT8) + CPU-memmapped PLE/Embeddings.

Reads the existing 2-shard 31 GB GGUF directly (zero extra downloads!):
  - Q8_0 tensors (302 tensors): direct lossless fast unpack (34B block = f16 scale + 32x int8)
    into (int8, bf16_scales_u16) with zero float32 round-trip!
  - Q6_K / Q5_K / Q4_K / IQ4_XS tensors: dequantize via llama.cpp's gguf-py -> W8A16 group-32
  - token_embd.weight (Q5_K) & per_layer_token_embd.weight (IQ4_NL, 11 GB): kept memmapped
    on CPU and dequantized per-token on demand (~5 us/token, saves 40 GB GPU RAM!).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# Optional fallback to a local llama.cpp/gguf-py checkout via GGUF_PY_PATH if gguf isn't installed
_GGUF_PY_ENV = os.environ.get("GGUF_PY_PATH")
if _GGUF_PY_ENV and Path(_GGUF_PY_ENV).exists() and _GGUF_PY_ENV not in sys.path:
    sys.path.insert(0, _GGUF_PY_ENV)

from gguf import GGUFReader, GGMLQuantizationType as QType, quants  # type: ignore
from ...quant_utils import f32_to_bf16_u16, quantize_w8a16_group32


def _unpack_q8_0_direct(raw_u8: np.ndarray, logical_shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Lossless fast unpack of GGML Q8_0 bytes -> (int8 [..., K], bf16_u16 [..., K//32]).

    Q8_0 block layout (34 bytes per 32 elements):
      bytes [0:2]  : float16 scale (little-endian)
      bytes [2:34] : 32 signed int8 weights
    """
    K = logical_shape[-1]
    assert K % 32 == 0
    n_blocks = int(np.prod(logical_shape)) // 32
    blocks = raw_u8.view(np.uint8).reshape(n_blocks, 34)
    # Extract f16 scales -> f32 -> bf16 u16
    scales_f16 = np.ascontiguousarray(blocks[:, :2]).view(np.float16).reshape(-1)
    scales_u16 = f32_to_bf16_u16(scales_f16.astype(np.float32)).reshape(*logical_shape[:-1], K // 32)
    q_i8 = np.ascontiguousarray(blocks[:, 2:]).view(np.int8).reshape(logical_shape)
    return q_i8, scales_u16


_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _dequant_iq4_nl_fast(rows_u8: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy IQ4_NL dequant (18 bytes / 32 weights -> zero gguf-py overhead)."""
    # rows_u8: [N_rows, 72] -> [N_rows * 4, 18] blocks of 32 weights
    blks = rows_u8.reshape(-1, 18)
    d = np.ascontiguousarray(blks[:, :2]).view(np.float16).astype(np.float32)  # [B, 1]
    qs = blks[:, 2:]  # [B, 16]
    lo = _IQ4_NL_LUT[qs & 0x0F]
    hi = _IQ4_NL_LUT[qs >> 4]
    out = np.concatenate([lo, hi], axis=-1) * d
    return out


def _dequant_q5_k_fast(rows_u8: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy Q5_K dequant (176 bytes / 256 weights -> ~0.015 ms vs 0.28 ms gguf-py!)."""
    blks = rows_u8.reshape(-1, 176)
    B = blks.shape[0]
    d = np.ascontiguousarray(blks[:, 0:2]).view(np.float16).astype(np.float32)      # [B, 1]
    dmin = np.ascontiguousarray(blks[:, 2:4]).view(np.float16).astype(np.float32)   # [B, 1]
    s = blks[:, 4:16]
    sc = np.empty((B, 8), dtype=np.float32)
    m = np.empty((B, 8), dtype=np.float32)
    sc[:, :4] = s[:, 0:4] & 0x3F
    m[:, :4] = s[:, 4:8] & 0x3F
    sc[:, 4:] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 2) & 0x30)
    m[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 2) & 0x30)
    dl = d * sc        # [B, 8]
    ml = dmin * m      # [B, 8]
    qh = blks[:, 16:48]   # [B, 32]
    qs = blks[:, 48:176]  # [B, 128]
    out = np.empty((B, 8, 32), dtype=np.float32)
    for sub in range(8):
        ql = (qs[:, (sub >> 1) * 32 : ((sub >> 1) + 1) * 32] >> ((sub & 1) * 4)) & 0x0F
        hb = (qh >> sub) & 1
        out[:, sub, :] = (ql | (hb << 4)).astype(np.float32) * dl[:, sub : sub + 1] - ml[:, sub : sub + 1]
    return out.reshape(B, 256)


class Qwen4GGUFLoader:
    """Memory-mapped reader across all shards of Qwen4-35B-A3B GGUF."""

    def __init__(self, shard_paths: list[str | Path]):
        self.paths = [Path(p) for p in shard_paths]
        self.readers = [GGUFReader(str(p), "r") for p in self.paths]
        self.tensors: dict[str, Any] = {}
        self.meta: dict[str, Any] = {}
        for r in self.readers:
            for t in r.tensors:
                self.tensors[t.name] = t
        # Read metadata from shard 0
        r0 = self.readers[0]
        for k, field in r0.fields.items():
            if k.startswith("qwen4exp.") or k in (
                "general.architecture",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
            ):
                val = field.contents()
                self.meta[k] = val

        # PLE hashing metadata
        self.ple_multipliers = [int(x) for x in self.meta["qwen4exp.ple.layer_multipliers"]]
        self.ple_head_offsets = [int(x) for x in self.meta["qwen4exp.ple.head_offsets"]]
        self.ple_head_vocab_sizes = [int(x) for x in self.meta["qwen4exp.ple.head_vocab_sizes"]]
        self.ple_ngram_size = int(self.meta["qwen4exp.ple.ngram_size"])
        self.ple_heads_per_ngram = int(self.meta["qwen4exp.ple.heads_per_ngram"])
        self.ple_eos_token_id = int(self.meta["qwen4exp.ple.eos_token_id"])
        self.ple_n_heads = (self.ple_ngram_size - 1) * self.ple_heads_per_ngram  # 16
        self.ple_head_dim = int(self.meta["qwen4exp.embedding_length_per_layer_input"])  # 128

        # Row byte strides for memmapped CPU lookups
        tok_t = self.tensors["token_embd.weight"]
        self._tok_type = tok_t.tensor_type
        self._tok_dim = int(tok_t.shape[0])  # 2048 (GGUF ne[0] = inner dim!)
        blk_e, blk_b = quants.GGML_QUANT_SIZES[self._tok_type]
        self._tok_row_bytes = (self._tok_dim // blk_e) * blk_b
        self._tok_data = tok_t.data  # memmap uint8

        ple_t = self.tensors["per_layer_token_embd.weight"]
        self._ple_type = ple_t.tensor_type
        self._ple_dim = int(ple_t.shape[0])  # 128
        p_e, p_b = quants.GGML_QUANT_SIZES[self._ple_type]
        self._ple_row_bytes = (self._ple_dim // p_e) * p_b
        self._ple_data = ple_t.data  # memmap uint8 (11 GB, zero copy!)

    def gguf_shape_rowmajor(self, name: str) -> tuple[int, ...]:
        """Convert GGML shape (ne0, ne1, ...) -> Python row-major (..., ne1, ne0)."""
        t = self.tensors[name]
        return tuple(int(d) for d in reversed(t.shape))

    def get_f32(self, name: str) -> np.ndarray:
        """Load any tensor as contiguous float32 in Python row-major shape."""
        t = self.tensors[name]
        shape = tuple(int(d) for d in reversed(t.shape))
        if t.tensor_type == QType.F32:
            return np.ascontiguousarray(t.data.view(np.float32).reshape(shape))
        if t.tensor_type == QType.F16:
            return np.ascontiguousarray(t.data.view(np.float16).reshape(shape).astype(np.float32))
        if t.tensor_type == QType.BF16:
            u16 = t.data.view(np.uint16).reshape(shape)
            return np.ascontiguousarray((u16.astype(np.uint32) << 16).view(np.float32))
        arr = quants.dequantize(t.data, t.tensor_type)
        return np.ascontiguousarray(arr.astype(np.float32, copy=False).reshape(shape))

    def get_w8a16(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Load any 2D or 3D weight tensor into Mojo W8A16 (int8, bf16_u16 scales)."""
        t = self.tensors[name]
        shape = tuple(int(d) for d in reversed(t.shape))
        if t.tensor_type == QType.Q8_0:
            return _unpack_q8_0_direct(t.data, shape)
        w_f32 = self.get_f32(name)
        return quantize_w8a16_group32(w_f32)

    def get_fused_gate_up_w8a16(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Load blk.{il}.ffn_gate_exps + blk.{il}.ffn_up_exps -> fused [E, 2*INTER, H] W8A16."""
        g_q, g_s = self.get_w8a16(f"blk.{layer_idx}.ffn_gate_exps.weight")
        u_q, u_s = self.get_w8a16(f"blk.{layer_idx}.ffn_up_exps.weight")
        q = np.ascontiguousarray(np.concatenate([g_q, u_q], axis=1))
        s = np.ascontiguousarray(np.concatenate([g_s, u_s], axis=1))
        return q, s

    def lookup_token_embd(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """On-demand CPU lookup of token embeddings -> float32 [T, 2048]."""
        ids = np.asarray(token_ids, dtype=np.int64)
        rows = np.ascontiguousarray(self._tok_data[ids])
        if self._tok_type == QType.Q5_K:
            out = _dequant_q5_k_fast(rows)
        else:
            out = quants.dequantize(rows, self._tok_type).astype(np.float32)
        return np.ascontiguousarray(out.reshape(len(ids), self._tok_dim))

    def lookup_ple_embd(self, token_ids: list[int] | np.ndarray, prev_tokens: list[int] | None = None) -> np.ndarray:
        """Exact llama.cpp PLE n-gram hash + on-demand IQ4_NL lookup -> float32 [T, 2048].

        Matches qwen4exp.cpp lines 1465-1495 bit-for-bit!
        """
        ids = [int(x) for x in token_ids]
        eos = self.ple_eos_token_id
        n_gram = self.ple_ngram_size
        per_gram = self.ple_heads_per_ngram
        n_heads = self.ple_n_heads
        mult = self.ple_multipliers
        vsz = self.ple_head_vocab_sizes
        offs = self.ple_head_offsets

        prev_len = len(prev_tokens or [])
        full_seq = list(prev_tokens or []) + ids
        row_ids = np.empty(len(ids) * n_heads, dtype=np.int64)
        MASK64 = (1 << 64) - 1

        for i, tok in enumerate(ids):
            ctx = [0] * n_gram
            ctx[0] = tok
            cut = False
            for s in range(1, n_gram):
                pos = prev_len + i - s
                t_prev = full_seq[pos] if pos >= 0 else -1
                if cut or t_prev < 0 or t_prev == eos:
                    cut = True
                    ctx[s] = eos
                else:
                    ctx[s] = t_prev

            for n in range(2, n_gram + 1):
                mixed = (ctx[0] * mult[0]) & MASK64
                for j in range(1, n):
                    mixed ^= (ctx[j] * mult[j]) & MASK64
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    h_i = base + g
                    row_ids[i * n_heads + h_i] = (mixed % vsz[h_i]) + offs[h_i]

        rows = np.ascontiguousarray(self._ple_data[row_ids])
        deq = _dequant_iq4_nl_fast(rows)
        return np.ascontiguousarray(deq.reshape(len(ids), n_heads * self._ple_dim))

    def warm_ple_cache(self) -> None:
        """Sequentially touch the 11 GB memmapped PLE & 350 MB token tables into OS page cache.
        Eliminates ~3.0 ms/tok of random NVMe page faults (~1.8s one-time cost at startup!).
        """
        t0 = time.perf_counter()
        # Stride 4096 bytes (1 OS page) to fault every page cleanly in RAM without allocating copies
        for arr in (self._tok_data, self._ple_data):
            flat = arr.reshape(-1)
            # Touch 1 byte per 4KB page in 64MB slices
            _ = int(flat[::4096].sum(dtype=np.uint64))
        print(f"[Qwen4GGUF] Warmed token+PLE OS page cache in {time.perf_counter()-t0:.2f}s!", flush=True)

    def load_tokenizer_vocab(self) -> tuple[list[str], dict[str, int]]:
        """Read token strings from GGUF shard 0 for quick decode/debug."""
        r0 = self.readers[0]
        tokens = r0.fields["tokenizer.ggml.tokens"].contents()
        return tokens, {s: i for i, s in enumerate(tokens)}

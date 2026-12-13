"""Qwen4-35B-A3B MAX + Mojo engine (512K-1M context, QSA sparse attention, Layer-40 MTP)."""
from .decoder import Qwen4MAXDecoder
from .gguf_loader import Qwen4GGUFLoader
from .gguf_tokenizer import Qwen4GGUFTokenizer

__all__ = ["Qwen4GGUFLoader", "Qwen4GGUFTokenizer", "Qwen4MAXDecoder"]

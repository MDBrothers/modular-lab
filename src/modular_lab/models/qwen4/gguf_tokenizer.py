"""Zero-download Rust BPE Tokenizer built directly from Qwen4 GGUF metadata."""
from __future__ import annotations

from typing import Any

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers


class Qwen4GGUFTokenizer:
    """Fast HF Rust BPE tokenizer loaded directly from Qwen4GGUFLoader (zero external files!)."""

    def __init__(self, loader: Any):
        r0 = loader.readers[0]
        tokens: list[str] = r0.fields["tokenizer.ggml.tokens"].contents()
        merges_raw: list[str] = r0.fields["tokenizer.ggml.merges"].contents()
        token_types: list[int] = (
            list(r0.fields["tokenizer.ggml.token_type"].contents())
            if "tokenizer.ggml.token_type" in r0.fields
            else [1] * len(tokens)
        )

        self.vocab_list = tokens
        vocab = {tok: i for i, tok in enumerate(tokens)}
        merges = [tuple(m.split(" ", 1)) for m in merges_raw]

        tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()

        specials = [
            AddedToken(tokens[i], special=True)
            for i, tt in enumerate(token_types)
            if int(tt) == 3  # GGML_TOKEN_TYPE_CONTROL
        ]
        # Also ensure Qwen4 ChatML / thinking tags are treated as atomic tokens if present
        for extra in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
            if extra in vocab:
                specials.append(AddedToken(extra, special=True))
        tok.add_special_tokens(specials)

        self._tok = tok
        self.eos_token_id = int(r0.fields["tokenizer.ggml.eos_token_id"].contents())
        self.eos_ids = {self.eos_token_id}
        for s in ("<|im_end|>", "<|endoftext|>"):
            if s in vocab:
                self.eos_ids.add(vocab[s])

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool = False,
    ) -> str:
        """Format OpenAI chat messages into Qwen4 ChatML prompt."""
        parts: list[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
                )
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if not enable_thinking:
            parts.append("<think>\n\n</think>\n")
        return "".join(parts)

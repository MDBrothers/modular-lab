"""Zero-download Rust BPE Tokenizer built directly from Qwen4 GGUF metadata."""
from __future__ import annotations

import json
from typing import Any

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

QWEN4_PRE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_EFFORT_ALIASES = {
    "none": "off",
    "off": "off",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
}

_EXTRA_SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
)


def resolve_reasoning_effort(
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Resolve Qwen4 ChatML reasoning effort in ('off', 'low', 'high', 'xhigh')."""
    norm_effort: str | None = None
    if reasoning_effort is not None and str(reasoning_effort).strip():
        key = str(reasoning_effort).strip().lower()
        if key not in _EFFORT_ALIASES:
            raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}")
        norm_effort = _EFFORT_ALIASES[key]

    if enable_thinking is None:
        return norm_effort if norm_effort is not None else "high"
    if enable_thinking:
        if norm_effort == "off":
            return "high"
        return norm_effort if norm_effort is not None else "high"
    return "off"


def _render_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                tp = item.get("type")
                if tp == "text":
                    out.append(str(item.get("text") or ""))
                elif tp in ("image", "image_url"):
                    out.append("<|vision_start|><|image_pad|><|vision_end|>")
                elif tp in ("video", "video_url"):
                    out.append("<|vision_start|><|video_pad|><|vision_end|>")
                elif tp in ("audio", "audio_url"):
                    out.append("<|audio_start|><|audio_pad|><|audio_end|>")
        return "".join(out)
    return json.dumps(content, ensure_ascii=False)


def _render_reasoning(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        parts: list[str] = []
        for item in reasoning:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text"):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(reasoning, ensure_ascii=False)


def _render_tools(tools: list[dict[str, Any]]) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in tools:
        if tool.get("type") == "function" and "function" in tool:
            spec = tool
        elif "function" in tool:
            spec = {"type": "function", "function": tool["function"]}
        else:
            spec = {"type": "function", "function": tool}
        lines.append(json.dumps(spec, ensure_ascii=False))
    lines.extend([
        "</tools>",
        "",
        "If you choose to call a function, use exactly this format:",
        "<tool_call>",
        "<function={function-name}>",
        "<parameter={parameter-name}>",
        "{parameter-value}",
        "</parameter>",
        "</function>",
        "</tool_call>",
    ])
    return "\n".join(lines)


def _render_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", ""))
        args = fn.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                pass
        parts.append(f"<tool_call>\n<function={name}>\n")
        if isinstance(args, dict):
            for k, v in args.items():
                k_str = k if isinstance(k, str) else json.dumps(k, ensure_ascii=False)
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                parts.append(f"<parameter={k_str}>\n{v_str}\n</parameter>\n")
        parts.append("</function>\n</tool_call>")
    return "".join(parts)


def order_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order contiguous tool responses by matching assistant tool_call IDs (matches Qwen4 ChatML)."""
    ordered: list[dict[str, Any]] = []
    call_ids: list[str] = []
    pending: list[tuple[int | None, dict[str, Any]]] = []
    unresolved = False
    for msg in list(messages) + [None]:  # type: ignore[list-item]
        if msg is None or msg.get("role") != "tool":
            if not unresolved and pending:
                pending.sort(key=lambda x: x[0] if x[0] is not None else 0)
            for _, item in pending:
                ordered.append(item)
            pending = []
            unresolved = False
            if msg is not None:
                if msg.get("role") == "assistant":
                    call_ids = [
                        str(tc["id"])
                        for tc in (msg.get("tool_calls") or [])
                        if isinstance(tc, dict) and tc.get("id") is not None
                    ]
                ordered.append(msg)
        else:
            cid = msg.get("tool_call_id")
            pos = None
            if cid is not None and str(cid) in call_ids:
                pos = call_ids.index(str(cid))
            else:
                unresolved = True
            pending.append((pos, msg))
    return ordered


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
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        merges = [tuple(m.split(" ", 1)) for m in merges_raw]

        pre_name = (
            str(r0.fields["tokenizer.ggml.pre"].contents()).strip().lower()
            if "tokenizer.ggml.pre" in r0.fields
            else "qwen4"
        )
        self.pre_tokenizer_name = pre_name
        ignore_merges = pre_name in ("qwen4", "qwen35")

        tok = Tokenizer(models.BPE(vocab=self.vocab, merges=merges, ignore_merges=ignore_merges))
        if pre_name in ("qwen4", "qwen35", "qwen2"):
            tok.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(QWEN4_PRE_REGEX), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ])
        else:
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()

        seen_special: set[str] = set()
        specials: list[AddedToken] = []
        for i, tt in enumerate(token_types):
            if int(tt) == 3:
                s = tokens[i]
                if s not in seen_special:
                    seen_special.add(s)
                    specials.append(AddedToken(s, special=True))
        for extra in _EXTRA_SPECIAL_TOKENS:
            if extra in self.vocab and extra not in seen_special:
                seen_special.add(extra)
                specials.append(AddedToken(extra, special=True))
        tok.add_special_tokens(specials)

        self._tok = tok
        self.eos_token_id = int(r0.fields["tokenizer.ggml.eos_token_id"].contents())
        self.eos_ids = {self.eos_token_id}
        for s in ("<|im_end|>", "<|endoftext|>"):
            if s in self.vocab:
                self.eos_ids.add(self.vocab[s])
        self.vision_start_id = self.vocab.get("<|vision_start|>")
        self.vision_end_id = self.vocab.get("<|vision_end|>")
        self.image_pad_id = self.vocab.get("<|image_pad|>")

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if allow_special:
            return self._tok.encode(text, add_special_tokens=False).ids
        # Encode literal data segments cleanly without interpreting <|...|> control tokens if requested
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_raw(self, ids: list[int]) -> str:
        """Decode keeping <think>/<tool_call> tags intact while stripping EOS tokens."""
        text = self._tok.decode(ids, skip_special_tokens=False)
        for eos_tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            if eos_tok in text:
                text = text.replace(eos_tok, "")
        return text

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool = True,
        add_generation_prompt: bool = True,
    ) -> str:
        """Format OpenAI chat messages + tools + reasoning effort into exact Qwen4 ChatML."""
        effort = resolve_reasoning_effort(enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        ordered = order_chat_messages(messages)

        last_user = -1
        if not preserve_thinking:
            for idx, m in enumerate(ordered):
                if m.get("role") == "user":
                    last_user = idx

        parts: list[str] = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
        if tools:
            parts.append("\n\n")
            parts.append(_render_tools(tools))
        parts.append("<|im_end|>\n")

        for idx, m in enumerate(ordered):
            raw_role = str(m.get("role", "user"))
            role = "system" if raw_role == "developer" else raw_role
            if role in ("system", "user"):
                parts.append(f"<|im_start|>{role}\n{_render_content(m.get('content'))}<|im_end|>\n")
            elif role == "assistant":
                if not preserve_thinking and idx < last_user:
                    reasoning = ""
                elif "reasoning_content" in m:
                    reasoning = _render_reasoning(m.get("reasoning_content")).strip()
                elif "reasoning" in m:
                    reasoning = _render_reasoning(m.get("reasoning")).strip()
                else:
                    reasoning = ""
                content = _render_content(m.get("content")).strip()
                tc_xml = _render_tool_calls(m["tool_calls"]) if m.get("tool_calls") else ""
                parts.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content}{tc_xml}<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>tool\n{_render_content(m.get('content'))}\n<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{_render_content(m.get('content'))}<|im_end|>\n")

        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>")
            if effort == "off":
                parts.append("</think>")
        return "".join(parts)

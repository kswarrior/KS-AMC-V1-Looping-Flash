"""Real instruction/code, JSON, and tool-calling data for Qwen-derived KS AMC.

This module only consumes real public datasets already downloaded under
``models/datasets`` (or caller-supplied paths); nothing here synthesises
examples or labels.  Source files are hashed and filtering counts are reported
so training provenance can be audited.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, IterableDataset

from .chat import (
    DEFAULT_SYSTEM_PROMPT,
    extract_json_value,
    format_chat_prompt,
    normalize_tool_definitions,
    parse_tool_calls,
    validate_json_schema,
)

CODEALPACA_PATH = (
    "models/datasets/sahil2801__CodeAlpaca-20k/code_alpaca_20k.json"
)
HERMES_TOOLS_PATH = (
    "models/datasets/NousResearch__hermes-function-calling-v1/"
    "func-calling-singleturn.json"
)
HERMES_JSON_PATH = (
    "models/datasets/NousResearch__hermes-function-calling-v1/"
    "json-mode-singleturn.json"
)
ALPACA_GENERAL_PATH = (
    "models/datasets/tatsu-lab__alpaca/alpaca_general_sample.json"
)
EOS_SEPARATOR_ID = 151643  # Qwen <|endoftext|> document separator

TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL | re.IGNORECASE)
SCHEMA_BLOCK_RE = re.compile(r"<schema>\s*(.*?)\s*</schema>", re.DOTALL | re.IGNORECASE)


def _extract_json_block(text: str, pattern: re.Pattern, expected_type: type):
    """Return the first tag body that parses as the expected JSON type.

    Hermes system prompts mention ``<tools> </tools>`` in prose before the
    real list, so scanning every tag body (instead of only the first regex
    match) is required.
    """
    last_error: Optional[Exception] = None
    for match in pattern.finditer(text or ""):
        body = match.group(1).strip()
        if not body:
            continue
        try:
            value = json.loads(body)
        except Exception as exc:
            last_error = exc
            continue
        if isinstance(value, expected_type):
            return value, None
        last_error = ValueError(
            f"expected {expected_type.__name__}, got {type(value).__name__}"
        )
    return None, last_error or ValueError("no matching JSON block found")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_list(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def _sample_indices(n: int, limit: int, seed: int) -> List[int]:
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices[: min(limit, n)]


def _encode_chat(
    tokenizer,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render a chat example and identify the supervised assistant tokens.

    The full chat text (without a generation prompt) is encoded once.  The
    assistant generation prefix is rendered separately with
    ``add_generation_prompt=True``; it must be an exact token prefix of the
    full example, otherwise we record the exact common-prefix length and
    report ``prompt_prefix_exact=False`` so audits stay truthful.
    """
    text = format_chat_prompt(
        tokenizer,
        messages,
        tools=tools,
        add_generation_prompt=False,
        system_prompt=None,
    )
    ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    prompt_text = format_chat_prompt(
        tokenizer,
        messages[:-1],
        tools=tools,
        add_generation_prompt=True,
        system_prompt=None,
    )
    prompt_ids = [
        int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)
    ]
    exact = bool(ids[: len(prompt_ids)] == prompt_ids)
    prompt_tokens = len(prompt_ids)
    if not exact:
        prompt_tokens = 0
        for a, b in zip(ids, prompt_ids):
            if a != b:
                break
            prompt_tokens += 1
        if prompt_tokens == 0:
            raise ValueError("Rendered assistant prompt is not a prefix of chat text")
    return {
        "text": text,
        "token_ids": ids,
        "prompt_text": prompt_text,
        "prompt_tokens": int(prompt_tokens),
        "prompt_prefix_exact": exact,
        "response_text": str(messages[-1].get("content", "")),
    }


def _length_ok(ids: Sequence[int], min_tokens: int, max_tokens: int) -> bool:
    return int(min_tokens) <= len(ids) <= int(max_tokens)


def collect_codealpaca(
    path: Path,
    tokenizer,
    *,
    limit: int = 800,
    seed: int = 42,
    min_tokens: int = 12,
    max_tokens: int = 128,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = _load_json_list(path)
    stats = {
        "source": "sahil2801/CodeAlpaca-20k",
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "rows_total": len(rows),
        "examined": 0,
        "kept": 0,
        "rejected_empty": 0,
        "rejected_length": 0,
    }
    examples: List[Dict[str, Any]] = []
    for idx in _sample_indices(len(rows), limit, seed):
        row = rows[idx]
        if not isinstance(row, dict):
            continue
        stats["examined"] += 1
        instruction = str(row.get("instruction") or "").strip()
        extra_input = str(row.get("input") or "").strip()
        output = str(row.get("output") or "").strip()
        if not instruction or not output:
            stats["rejected_empty"] += 1
            continue
        user = instruction
        if extra_input:
            user = f"{instruction}\n\nInput:\n{extra_input}"
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": output},
        ]
        encoded = _encode_chat(tokenizer, messages)
        ids = encoded["token_ids"]
        if not _length_ok(ids, min_tokens, max_tokens):
            stats["rejected_length"] += 1
            continue
        examples.append({
            "source": "CodeAlpaca-20k",
            "kind": "code_instruction",
            "row_index": int(idx),
            "text": encoded["text"],
            "token_ids": ids,
            "prompt_text": encoded["prompt_text"],
            "prompt_tokens": encoded["prompt_tokens"],
            "prompt_prefix_exact": encoded["prompt_prefix_exact"],
            "response_text": output,
            "prompt_chars": len(instruction) + len(extra_input),
            "response_chars": len(output),
        })
    stats["kept"] = len(examples)
    return examples, stats


def collect_alpaca_general(
    path: Path,
    tokenizer,
    *,
    limit: int = 800,
    seed: int = 77,
    min_tokens: int = 8,
    max_tokens: int = 256,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect natural-language instruction/response examples.

    These general conversational examples are essential to prevent the model
    from forgetting everyday chat/greeting behavior when it is also fine-tuned
    on code and structured tool/JSON data.  The source is the real Stanford
    Alpaca instruction dataset (sampled via the HuggingFace datasets-server);
    nothing here is synthesized.
    """
    rows = _load_json_list(path)
    stats = {
        "source": "tatsu-lab/alpaca",
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "rows_total": len(rows),
        "examined": 0,
        "kept": 0,
        "rejected_empty": 0,
        "rejected_length": 0,
    }
    examples: List[Dict[str, Any]] = []
    for idx in _sample_indices(len(rows), limit, seed):
        row = rows[idx]
        if not isinstance(row, dict):
            continue
        stats["examined"] += 1
        instruction = str(row.get("instruction") or "").strip()
        extra_input = str(row.get("input") or "").strip()
        output = str(row.get("output") or "").strip()
        if not instruction or not output:
            stats["rejected_empty"] += 1
            continue
        user = instruction
        if extra_input:
            user = f"{instruction}\n\nInput:\n{extra_input}"
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": output},
        ]
        encoded = _encode_chat(tokenizer, messages)
        ids = encoded["token_ids"]
        if not _length_ok(ids, min_tokens, max_tokens):
            stats["rejected_length"] += 1
            continue
        examples.append({
            "source": "tatsu-lab/alpaca",
            "kind": "general_instruction",
            "row_index": int(idx),
            "text": encoded["text"],
            "token_ids": ids,
            "prompt_text": encoded["prompt_text"],
            "prompt_tokens": encoded["prompt_tokens"],
            "prompt_prefix_exact": encoded["prompt_prefix_exact"],
            "response_text": output,
            "prompt_chars": len(instruction) + len(extra_input),
            "response_chars": len(output),
        })
    stats["kept"] = len(examples)
    return examples, stats


def collect_hermes_tools(
    path: Path,
    tokenizer,
    *,
    limit: int = 240,
    seed: int = 123,
    min_tokens: int = 24,
    max_tokens: int = 192,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = _load_json_list(path)
    stats = {
        "source": "NousResearch/hermes-function-calling-v1/func-calling-singleturn",
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "rows_total": len(rows),
        "examined": 0,
        "kept": 0,
        "rejected_parse": 0,
        "rejected_no_valid_call": 0,
        "rejected_length": 0,
    }
    examples: List[Dict[str, Any]] = []
    for idx in _sample_indices(len(rows), limit, seed):
        row = rows[idx]
        if not isinstance(row, dict):
            continue
        conv = row.get("conversations") or []
        if not isinstance(conv, list):
            continue
        stats["examined"] += 1
        system_value = ""
        user_value = None
        assistant_value = None
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", "")).lower()
            value = str(turn.get("value") or "")
            if role == "system" and not system_value:
                system_value = value
            elif role in ("human", "user") and user_value is None:
                user_value = value
            elif role in ("gpt", "assistant"):
                assistant_value = value
                break
        if user_value is None or assistant_value is None or not user_value.strip():
            stats["rejected_parse"] += 1
            continue
        raw_tools, raw_error = _extract_json_block(
            system_value, TOOLS_BLOCK_RE, list
        )
        if raw_error is not None or raw_tools is None:
            stats["rejected_parse"] += 1
            continue
        try:
            tools = normalize_tool_definitions(raw_tools)
        except Exception:
            stats["rejected_parse"] += 1
            continue
        if not tools:
            stats["rejected_parse"] += 1
            continue
        parsed = parse_tool_calls(assistant_value, tools)
        if not parsed["tool_calls"] or parsed["errors"]:
            stats["rejected_no_valid_call"] += 1
            continue
        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_value.strip()},
            {"role": "assistant", "content": assistant_value.strip()},
        ]
        encoded = _encode_chat(tokenizer, messages, tools=tools)
        ids = encoded["token_ids"]
        if not _length_ok(ids, min_tokens, max_tokens):
            stats["rejected_length"] += 1
            continue
        examples.append({
            "source": "Hermes-function-calling-v1",
            "kind": "tool_call",
            "row_index": int(idx),
            "text": encoded["text"],
            "token_ids": ids,
            "prompt_text": encoded["prompt_text"],
            "prompt_tokens": encoded["prompt_tokens"],
            "prompt_prefix_exact": encoded["prompt_prefix_exact"],
            "response_text": assistant_value.strip(),
            "tools": tools,
            "tool_call_count": len(parsed["tool_calls"]),
            "prompt_chars": len(user_value),
            "response_chars": len(assistant_value),
        })
    stats["kept"] = len(examples)
    return examples, stats


def collect_hermes_json(
    path: Path,
    tokenizer,
    *,
    limit: int = 240,
    seed: int = 7,
    min_tokens: int = 20,
    max_tokens: int = 192,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = _load_json_list(path)
    stats = {
        "source": "NousResearch/hermes-function-calling-v1/json-mode-singleturn",
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "rows_total": len(rows),
        "examined": 0,
        "kept": 0,
        "rejected_parse": 0,
        "rejected_schema": 0,
        "rejected_length": 0,
    }
    examples: List[Dict[str, Any]] = []
    for idx in _sample_indices(len(rows), limit, seed):
        row = rows[idx]
        if not isinstance(row, dict):
            continue
        conv = row.get("conversations") or []
        if not isinstance(conv, list):
            continue
        stats["examined"] += 1
        system_value = ""
        user_value = None
        assistant_value = None
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", "")).lower()
            value = str(turn.get("value") or "")
            if role == "system" and not system_value:
                system_value = value
            elif role in ("human", "user") and user_value is None:
                user_value = value
            elif role in ("gpt", "assistant"):
                assistant_value = value
                break
        if user_value is None or assistant_value is None or not user_value.strip():
            stats["rejected_parse"] += 1
            continue
        schema, schema_error = _extract_json_block(
            system_value, SCHEMA_BLOCK_RE, dict
        )
        if schema_error is not None or schema is None:
            stats["rejected_parse"] += 1
            continue
        data, parse_errors = extract_json_value(assistant_value)
        if parse_errors or data is None:
            stats["rejected_parse"] += 1
            continue
        schema_errors = validate_json_schema(data, schema)
        if schema_errors:
            stats["rejected_schema"] += 1
            continue
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        system = (
            DEFAULT_SYSTEM_PROMPT
            + "\n\nReturn ONLY one valid JSON value (no Markdown fences or explanation) "
            + "that conforms to this JSON Schema:\n<json_schema>\n"
            + schema_text
            + "\n</json_schema>"
        )
        target_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_value.strip()},
            {"role": "assistant", "content": target_json},
        ]
        encoded = _encode_chat(tokenizer, messages)
        ids = encoded["token_ids"]
        if not _length_ok(ids, min_tokens, max_tokens):
            stats["rejected_length"] += 1
            continue
        examples.append({
            "source": "Hermes-json-mode",
            "kind": "structured_json",
            "row_index": int(idx),
            "text": encoded["text"],
            "token_ids": ids,
            "prompt_text": encoded["prompt_text"],
            "prompt_tokens": encoded["prompt_tokens"],
            "prompt_prefix_exact": encoded["prompt_prefix_exact"],
            "response_text": target_json,
            "schema": schema,
            "prompt_chars": len(user_value),
            "response_chars": len(target_json),
        })
    stats["kept"] = len(examples)
    return examples, stats


class PackedTokenDataset(IterableDataset):
    """Yield fixed-length next-token pairs from a packed token stream.

    Tokens come from real formatted dataset examples, separated by the Qwen
    ``<|endoftext|>`` document token.  Chunks are non-overlapping windows of
    ``sequence_length + 1`` tokens; only the full packed stream is persisted in
    memory between epochs.
    """

    def __init__(
        self,
        token_ids: Sequence[int],
        sequence_length: int,
        *,
        shuffle: bool = False,
        seed: int = 42,
        max_chunks: Optional[int] = None,
        batch_repeat: int = 1,
    ):
        self.sequence_length = int(sequence_length)
        self.tokens = torch.tensor(list(token_ids), dtype=torch.long)
        stride = self.sequence_length + 1
        self.num_chunks = max(0, (self.tokens.numel() - 1) // stride)
        self.chunk_indices = list(range(self.num_chunks))
        if shuffle:
            random.Random(seed).shuffle(self.chunk_indices)
        if max_chunks is not None:
            self.chunk_indices = self.chunk_indices[: int(max_chunks)]
        self.batch_repeat = max(1, int(batch_repeat))

    def __len__(self) -> int:
        return len(self.chunk_indices) * self.batch_repeat

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        stride = self.sequence_length + 1
        for _ in range(self.batch_repeat):
            for chunk_idx in self.chunk_indices:
                start = chunk_idx * stride
                window = self.tokens[start:start + stride]
                if window.numel() != stride:
                    continue
                yield window[:-1].clone(), window[1:].clone()


def pack_examples(
    examples: Sequence[Dict[str, Any]],
    *,
    separator_id: int = EOS_SEPARATOR_ID,
) -> List[int]:
    tokens: List[int] = []
    for ex in examples:
        tokens.extend(int(x) for x in ex["token_ids"])
        tokens.append(int(separator_id))
    return tokens


def pack_examples_with_mask(
    examples: Sequence[Dict[str, Any]],
    *,
    separator_id: int = EOS_SEPARATOR_ID,
) -> Tuple[List[int], List[int]]:
    """Pack tokenized examples and a 1/0 supervised mask (assistant tokens=1).

    The assistant target mask includes the trailing ``<|im_end|>`` token so
    the model learns when to stop, but excludes the document separator.
    """
    tokens: List[int] = []
    mask: List[int] = []
    for ex in examples:
        ids = [int(x) for x in ex["token_ids"]]
        prompt_tokens = int(ex.get("prompt_tokens", 0))
        prompt_tokens = max(0, min(prompt_tokens, len(ids)))
        tokens.extend(ids)
        mask.extend([0] * prompt_tokens + [1] * (len(ids) - prompt_tokens))
        tokens.append(int(separator_id))
        mask.append(0)
    return tokens, mask


class AssistantPackedDataset(Dataset):
    """Fixed-length packed chunks with a supervised assistant-token mask."""

    def __init__(
        self,
        token_ids: Sequence[int],
        token_mask: Sequence[int],
        sequence_length: int,
        *,
        min_supervised_tokens: int = 4,
        shuffle: bool = False,
        seed: int = 42,
        max_windows: Optional[int] = None,
    ):
        self.sequence_length = int(sequence_length)
        if len(token_ids) != len(token_mask):
            raise ValueError("token_ids and token_mask lengths differ")
        self.inputs: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []
        self.masks: List[torch.Tensor] = []
        seq_len = self.sequence_length
        total = len(token_ids)
        for start in range(0, max(0, total - seq_len - 1) + 1, seq_len):
            inp = token_ids[start:start + seq_len]
            tgt = token_ids[start + 1:start + seq_len + 1]
            lab_mask = token_mask[start + 1:start + seq_len + 1]
            if len(inp) != seq_len or len(tgt) != seq_len:
                continue
            if int(sum(lab_mask)) < int(min_supervised_tokens):
                continue
            self.inputs.append(torch.tensor(inp, dtype=torch.long))
            self.labels.append(torch.tensor(tgt, dtype=torch.long))
            self.masks.append(torch.tensor(lab_mask, dtype=torch.bool))
        self.order = list(range(len(self.inputs)))
        if shuffle:
            random.Random(seed).shuffle(self.order)
        if max_windows is not None:
            self.order = self.order[: int(max_windows)]
        self.supervised_tokens = int(
            sum(int(m.sum().item()) for m in self.masks)
        )

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, index: int):
        idx = self.order[index]
        return self.inputs[idx], self.labels[idx], self.masks[idx]


def select_split(
    examples: Sequence[Dict[str, Any]],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[int], List[int]]:
    """Deterministically split examples into train/val without dropping sources."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    val_count = max(1, int(round(len(examples) * val_fraction))) if examples else 0
    val_indices = sorted(order[:val_count])
    train_indices = sorted(order[val_count:])
    train = [examples[i] for i in train_indices]
    val = [examples[i] for i in val_indices]
    return train, val, train_indices, val_indices


def build_qwen_agent_data(
    tokenizer,
    *,
    datasets_dir: str | Path = "models/datasets",
    max_code: int = 800,
    max_tools: int = 240,
    max_json: int = 240,
    max_general: int = 800,
    min_tokens: int = 12,
    max_tokens: int = 128,
    max_code_tokens: Optional[int] = None,
    max_tool_tokens: int = 768,
    max_json_tokens: int = 384,
    max_general_tokens: int = 256,
    seed: int = 42,
    val_fraction: float = 0.1,
) -> Dict[str, Any]:
    """Collect, filter, split, and pack real data into train/val streams.

    ``max_general`` controls how many natural-language instruction examples are
    included.  General conversational data is important: without it, fine-tuning
    on code/tool/JSON alone causes the model to forget everyday chat behavior.
    """
    root = Path(datasets_dir)
    code_path = path_for_dataset(root, CODEALPACA_PATH)
    tools_path = path_for_dataset(root, HERMES_TOOLS_PATH)
    json_path = path_for_dataset(root, HERMES_JSON_PATH)

    code_token_limit = int(max_code_tokens if max_code_tokens is not None else max_tokens)
    code, code_stats = collect_codealpaca(
        code_path, tokenizer, limit=max_code, seed=seed,
        min_tokens=min_tokens, max_tokens=code_token_limit,
    )
    tool_min_tokens = min(min_tokens + 12, max_tool_tokens)
    tools, tools_stats = collect_hermes_tools(
        tools_path, tokenizer, limit=max_tools, seed=seed + 1,
        min_tokens=tool_min_tokens, max_tokens=max_tool_tokens,
    )
    json_min_tokens = min(min_tokens + 8, max_json_tokens)
    js, json_stats = collect_hermes_json(
        json_path, tokenizer, limit=max_json, seed=seed + 2,
        min_tokens=json_min_tokens, max_tokens=max_json_tokens,
    )

    # General conversational data is optional but strongly recommended; degrade
    # gracefully (and report it) if the file is absent or max_general == 0.
    general: List[Dict[str, Any]] = []
    try:
        general_path = path_for_dataset(root, ALPACA_GENERAL_PATH)
    except FileNotFoundError:
        general_path = None
    if general_path is not None and int(max_general) > 0:
        general_min_tokens = min(max(4, min_tokens - 4), max_general_tokens)
        general, general_stats = collect_alpaca_general(
            general_path, tokenizer, limit=max_general, seed=seed + 3,
            min_tokens=general_min_tokens, max_tokens=int(max_general_tokens),
        )
    else:
        general_stats = {
            "source": "tatsu-lab/alpaca",
            "file": str(general_path) if general_path else ALPACA_GENERAL_PATH,
            "rows_total": 0,
            "examined": 0,
            "kept": 0,
            "note": "general data not collected (max_general=0 or file missing)",
        }

    examples = code + tools + js + general
    if not examples:
        raise RuntimeError("No real dataset examples passed filtering")
    train_examples, val_examples, train_indices, val_indices = select_split(
        examples, val_fraction=val_fraction, seed=seed
    )
    train_tokens = pack_examples(train_examples)
    val_tokens = pack_examples(val_examples)
    train_packed_tokens, train_packed_mask = pack_examples_with_mask(train_examples)
    val_packed_tokens, val_packed_mask = pack_examples_with_mask(val_examples)
    train_supervised_tokens = int(sum(train_packed_mask))
    val_supervised_tokens = int(sum(val_packed_mask))

    def source_counts(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in items:
            key = str(item.get("source"))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def kind_counts(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in items:
            key = str(item.get("kind"))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def kind_tokens(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        counts: Dict[str, Dict[str, int]] = {}
        for item in items:
            key = str(item.get("kind"))
            entry = counts.setdefault(
                key, {"examples": 0, "total_tokens": 0, "assistant_tokens": 0}
            )
            ids = item.get("token_ids") or []
            prompt = int(item.get("prompt_tokens", 0))
            entry["examples"] += 1
            entry["total_tokens"] += len(ids)
            entry["assistant_tokens"] += max(0, len(ids) - prompt)
        return counts

    def prefix_exact_counts(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        exact = sum(1 for item in items if item.get("prompt_prefix_exact"))
        return {"exact": exact, "total": len(items)}

    report = {
        "datasets": {
            "codealpaca": code_stats,
            "hermes_tools": tools_stats,
            "hermes_json": json_stats,
            "alpaca_general": general_stats,
        },
        "examples_total_after_filter": len(examples),
        "examples_by_source": source_counts(examples),
        "examples_by_kind": kind_counts(examples),
        "tokens_by_kind": kind_tokens(examples),
        "filters": {
            "min_tokens": int(min_tokens),
            "max_tokens_code": code_token_limit,
            "max_tokens_tool": int(max_tool_tokens),
            "max_tokens_json": int(max_json_tokens),
            "max_tokens_general": int(max_general_tokens),
        },
        "split": {
            "seed": int(seed),
            "val_fraction": float(val_fraction),
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "train_by_source": source_counts(train_examples),
            "val_by_source": source_counts(val_examples),
            "train_by_kind": kind_counts(train_examples),
            "val_by_kind": kind_counts(val_examples),
            "train_prefix_exact": prefix_exact_counts(train_examples),
            "val_prefix_exact": prefix_exact_counts(val_examples),
            "train_tokens": len(train_tokens),
            "val_tokens": len(val_tokens),
            "train_supervised_assistant_tokens": train_supervised_tokens,
            "val_supervised_assistant_tokens": val_supervised_tokens,
            "separator_token_id": int(EOS_SEPARATOR_ID),
        },
    }
    return {
        "train_examples": train_examples,
        "val_examples": val_examples,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_packed_tokens": train_packed_tokens,
        "train_packed_mask": train_packed_mask,
        "val_packed_tokens": val_packed_tokens,
        "val_packed_mask": val_packed_mask,
        "report": report,
    }


def path_for_dataset(root: Path, default_relative: str) -> Path:
    direct = root / default_relative
    if direct.exists():
        return direct
    # Also accept a parent ``models`` directory by taking models/datasets path tail.
    marker = "datasets/"
    if marker in default_relative:
        direct2 = root / default_relative.split(marker, 1)[1]
        if direct2.exists():
            return direct2
    repo_default = Path(__file__).resolve().parents[2] / default_relative
    if repo_default.exists():
        return repo_default
    raise FileNotFoundError(f"Dataset file not found: {direct} (or {repo_default})")

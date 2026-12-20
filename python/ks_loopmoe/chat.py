"""Chat, structured JSON, and tool-calling helpers for KS AMC Flash Qwen checkpoints.

The official Qwen2.5 tokenizer chat template is reused unchanged (loaded via
``transformers.AutoTokenizer`` from the checkpoint's tokenizer files).  The
assistant identity is always KS AMC Flash: a truthful KS AMC system message is
supplied whenever the caller does not provide one, so the model does not
impersonate the source model it was converted from.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

DEFAULT_SYSTEM_PROMPT = (
    "You are KS AMC Flash, a helpful coding assistant. "
    "You are a KS AMC V1 Looping Flash (LoopMoE) model. "
    "Answer clearly, truthfully, and concisely."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
GEMMA4_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>\s*(.*?)\s*<tool_call\|>", re.DOTALL
)


def _resolve_special_token_id(tokenizer: Any, token: str) -> Optional[int]:
    """Return the id only when ``token`` is an exact vocabulary token.

    Many tokenizers silently map an unknown string to the UNK token id (e.g.
    Gemma maps Qwen's ``<|im_end|>`` to ``<unk>``); round-tripping the id back
    to the token prevents those bogus stop ids from being added.
    """
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    if not isinstance(token_id, int) or token_id < 0:
        return None
    try:
        roundtrip = tokenizer.convert_ids_to_tokens(token_id)
    except Exception:
        roundtrip = None
    if roundtrip != token:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    unk_token = getattr(tokenizer, "unk_token", None)
    if token_id == unk_id and token != unk_token:
        return None
    return int(token_id)


def get_stop_token_ids(tokenizer: Any, tokenizer_path: Optional[str] = None) -> List[int]:
    """Resolve generation stop ids from the tokenizer + generation_config.

    ``generation_config.json`` is authoritative when present (Gemma 4:
    ``[<eos>=1, <turn|>=106, <|tool_response>=50]``; Qwen2.5:
    ``<|im_end|>`` / ``<|endoftext|>``).  Tokens are only added when they
    actually exist in the vocabulary.
    """
    ids: List[int] = []
    if tokenizer_path is not None:
        directory = Path(tokenizer_path)
        if directory.is_file():
            directory = directory.parent
        gen_path = directory / "generation_config.json"
        if gen_path.exists():
            try:
                gen_cfg = json.loads(gen_path.read_text(encoding="utf-8"))
                eos = gen_cfg.get("eos_token_id")
                if isinstance(eos, int):
                    ids.append(int(eos))
                elif isinstance(eos, (list, tuple)):
                    ids.extend(int(x) for x in eos if isinstance(x, int))
            except Exception:
                pass
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(int(eos))
    elif isinstance(eos, (list, tuple)):
        ids.extend(int(x) for x in eos if isinstance(x, int))
    for token in ("<|im_end|>", "<|endoftext|>", "<eos>", "<turn|>"):
        token_id = _resolve_special_token_id(tokenizer, token)
        if token_id is not None:
            ids.append(token_id)
    out: List[int] = []
    for token_id in ids:
        if token_id not in out:
            out.append(token_id)
    return out


def load_chat_tokenizer(tokenizer_path: str) -> Any:
    """Load the official Hugging Face ``AutoTokenizer`` with its chat template.

    Used for Qwen2.5 and Gemma-4-derived checkpoints whose canonical chat
    template is shipped with the tokenizer files.
    """
    from transformers import AutoTokenizer

    path = Path(tokenizer_path)
    if path.is_file():
        path = path.parent
    if not (path / "tokenizer.json").exists():
        raise FileNotFoundError(f"Tokenizer not found under: {path}")
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)



def normalize_messages(
    messages: Sequence[Dict[str, Any]],
    *,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Copy messages and ensure a truthful KS AMC system message is present."""
    normalized: List[Dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        item: Dict[str, Any] = {"role": role, "content": content}
        for key in ("tool_calls", "name", "tool_call_id"):
            if key in message:
                item[key] = message[key]
        normalized.append(item)
    if not normalized or normalized[0].get("role") != "system":
        normalized.insert(
            0,
            {
                "role": "system",
                "content": system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT,
            },
        )
    elif system_prompt is not None:
        normalized[0] = {"role": "system", "content": str(system_prompt)}
    return normalized


def format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render messages with the official tokenizer chat template."""
    normalized = normalize_messages(messages, system_prompt=system_prompt)
    kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if tools:
        kwargs["tools"] = list(tools)
    return tokenizer.apply_chat_template(normalized, **kwargs)


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool = False) -> List[int]:
    encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    return [int(x) for x in encoded]


def _decode(tokenizer: Any, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


# Gemma 4 native tool calls use special tokens as structural syntax.  A plain
# ``skip_special_tokens=True`` decode removes them (and the string delimiters),
# corrupting the call before ``parse_tool_calls`` can see it.  Keep these
# markers while stripping every other control token for display/parsing.
GEMMA_TOOL_MARKERS = ("<|tool_call>", "<tool_call|>", '<|"|>')


def decode_chat_visible(tokenizer: Any, ids: Sequence[int]) -> str:
    """Decode generated ids while preserving Gemma native tool-call syntax."""
    specials = list(getattr(tokenizer, "all_special_tokens", []) or [])
    if any(marker in specials for marker in GEMMA_TOOL_MARKERS):
        text = tokenizer.decode(list(ids), skip_special_tokens=False)
        for token in sorted(specials, key=len, reverse=True):
            if token and token not in GEMMA_TOOL_MARKERS:
                text = text.replace(token, "")
        return text
    return tokenizer.decode(list(ids), skip_special_tokens=True)


def fit_messages_to_budget(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    max_context: int,
    max_new_tokens: int,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str, List[int]]:
    """Drop oldest conversation turns until the rendered prompt fits."""
    normalized = normalize_messages(messages, system_prompt=system_prompt)
    system = normalized[:1]
    rest = normalized[1:]
    budget = int(max_context) - int(max_new_tokens)
    if budget < 16:
        raise ValueError(
            f"max_new_tokens={max_new_tokens} leaves no room in context {max_context}"
        )

    # Try progressively fewer oldest turns.
    for start in range(0, max(0, len(rest) - 0)):
        candidate = system + rest[start:]
        prompt = format_chat_prompt(
            tokenizer,
            candidate,
            tools=tools,
            add_generation_prompt=True,
        )
        ids = _encode(tokenizer, prompt)
        if len(ids) <= budget:
            return candidate, prompt, ids
        if not rest[start:]:
            break
    # Last resort: keep system + final user message; if still long, truncate
    # the final message text from the left until the template fits.
    if not rest:
        raise ValueError("System prompt alone exceeds context budget")
    last = dict(rest[-1])
    content = str(last.get("content", ""))
    # Binary search on retained suffix characters.
    lo, hi = 0, len(content)
    best_prompt = None
    best_ids = None
    best_content = content
    while lo <= hi:
        mid = (lo + hi) // 2
        trial_content = content[mid:]
        trial_msg = dict(last, content=trial_content)
        trial_prompt = format_chat_prompt(
            tokenizer,
            system + [trial_msg],
            tools=tools,
            add_generation_prompt=True,
        )
        trial_ids = _encode(tokenizer, trial_prompt)
        if len(trial_ids) <= budget:
            best_prompt = trial_prompt
            best_ids = trial_ids
            best_content = trial_content
            hi = mid - 1
        else:
            lo = mid + 1
    if best_ids is None:
        raise ValueError(
            "Even the final user message cannot fit within the context budget"
        )
    return system + [dict(last, content=best_content)], best_prompt, best_ids


@torch.inference_mode()
def generate_chat(
    model: Any,
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    stop_token_ids: Optional[Sequence[int]] = None,
    tokenizer_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate an assistant reply with fair truncation and multi-EOS stopping."""
    max_context = int(getattr(model.config, "max_sequence_length", 4096))
    max_new = max(1, int(max_new_tokens))
    if max_new >= max_context:
        max_new = max_context - 1
    prepared, prompt_text, ids = fit_messages_to_budget(
        tokenizer,
        messages,
        max_context=max_context,
        max_new_tokens=max_new,
        tools=tools,
        system_prompt=system_prompt,
    )
    if stop_token_ids is None:
        stop_token_ids = get_stop_token_ids(tokenizer, tokenizer_path)
    else:
        stop_token_ids = [int(x) for x in stop_token_ids]

    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    start = time.time()
    try:
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=list(stop_token_ids) if stop_token_ids else None,
        )
        elapsed = time.time() - start
    finally:
        if was_training:
            model.train()

    new_ids = [int(x) for x in output_ids[0, len(ids):].tolist()]
    # Strip trailing stop tokens from the visible continuation.
    visible_ids = [x for x in new_ids if x not in set(stop_token_ids)]
    continuation = decode_chat_visible(tokenizer, visible_ids)
    return {
        "messages": prepared,
        "prompt_text": prompt_text,
        "prompt_tokens": len(ids),
        "continuation": continuation,
        "response": continuation.strip(),
        "tokens_generated": len(new_ids),
        "stop_token_ids": stop_token_ids,
        "time_seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / max(elapsed, 1e-6), 2),
    }


@torch.inference_mode()
def generate_chat_stream(
    model: Any,
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_k: Optional[int] = None,
    top_p: float = 0.95,
    stop_token_ids: Optional[Sequence[int]] = None,
    tokenizer_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Stream a chat reply, yielding events as tokens are produced.

    Mirrors :func:`generate_chat`'s prompt fitting and multi-EOS stopping, but
    yields incrementally so a server can stream partial output to the client.
    Each intermediate event is ``{"text": <decoded so far>, "done": False}``;
    the final event adds metadata (``done=True`` plus ``prompt_tokens``,
    ``tokens_generated``, ``time_seconds``, ``messages``, ``prompt_text``).
    """
    max_context = int(getattr(model.config, "max_sequence_length", 4096))
    max_new = max(1, int(max_new_tokens))
    if max_new >= max_context:
        max_new = max_context - 1
    prepared, prompt_text, ids = fit_messages_to_budget(
        tokenizer,
        messages,
        max_context=max_context,
        max_new_tokens=max_new,
        tools=tools,
        system_prompt=system_prompt,
    )
    if stop_token_ids is None:
        stop_token_ids = get_stop_token_ids(tokenizer, tokenizer_path)
    else:
        stop_token_ids = [int(x) for x in stop_token_ids]
    stop_set = set(stop_token_ids)

    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    start = time.time()
    gen_ids: List[int] = []
    try:
        for token_id in model.generate_stream(
            input_ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=list(stop_token_ids) if stop_token_ids else None,
        ):
            token_id = int(token_id)
            if token_id in stop_set:
                break
            gen_ids.append(token_id)
            yield {
                "text": decode_chat_visible(tokenizer, gen_ids),
                "done": False,
            }
    finally:
        if was_training:
            model.train()

    elapsed = time.time() - start
    yield {
        "text": decode_chat_visible(tokenizer, gen_ids),
        "done": True,
        "messages": prepared,
        "prompt_text": prompt_text,
        "prompt_tokens": len(ids),
        "tokens_generated": len(gen_ids),
        "stop_token_ids": stop_token_ids,
        "time_seconds": round(elapsed, 3),
        "tokens_per_second": round(len(gen_ids) / max(elapsed, 1e-6), 2),
    }


# ---------------------------------------------------------------------------
# JSON Schema validation / structured JSON
# ---------------------------------------------------------------------------
def _json_type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_json_schema(
    instance: Any,
    schema: Optional[Dict[str, Any]],
    path: str = "$",
) -> List[str]:
    """Validate a JSON value against the supported JSON Schema subset."""
    errors: List[str] = []
    if not schema:
        return errors
    if not isinstance(schema, dict):
        return [f"{path}: schema must be an object"]

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_json_type_ok(instance, t) for t in allowed):
            errors.append(
                f"{path}: expected type {expected_type!r}, got {type(instance).__name__}"
            )
            return errors

    if isinstance(instance, dict):
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in instance:
                errors.append(f"{path}: missing required property {key!r}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(instance) - set(props))
            if extra:
                errors.append(f"{path}: unexpected properties {extra}")
        for key, value in instance.items():
            if key in props:
                errors.extend(validate_json_schema(value, props[key], f"{path}.{key}"))
    elif isinstance(instance, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_json_schema(item, items_schema, f"{path}[{idx}]"))
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(instance) < min_items:
            errors.append(f"{path}: array length {len(instance)} < minItems {min_items}")
        if isinstance(max_items, int) and len(instance) > max_items:
            errors.append(f"{path}: array length {len(instance)} > maxItems {max_items}")
    elif isinstance(instance, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(instance) < min_len:
            errors.append(f"{path}: string length {len(instance)} < minLength {min_len}")
        if isinstance(max_len, int) and len(instance) > max_len:
            errors.append(f"{path}: string length {len(instance)} > maxLength {max_len}")
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and re.search(pattern, instance) is None:
            errors.append(f"{path}: string does not match pattern {pattern!r}")
    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if isinstance(minimum, (int, float)) and instance < minimum:
            errors.append(f"{path}: value {instance} < minimum {minimum}")
        if isinstance(maximum, (int, float)) and instance > maximum:
            errors.append(f"{path}: value {instance} > maximum {maximum}")

    for keyword in ("anyOf", "oneOf"):
        options = schema.get(keyword)
        if isinstance(options, list) and options:
            matches = sum(
                1
                for option in options
                if not validate_json_schema(instance, option, path)
            )
            if keyword == "anyOf" and matches < 1:
                errors.append(f"{path}: value matches none of anyOf schemas")
            if keyword == "oneOf" and matches != 1:
                errors.append(f"{path}: value matches {matches} oneOf schemas (need 1)")
    if "allOf" in schema and isinstance(schema["allOf"], list):
        for option in schema["allOf"]:
            errors.extend(validate_json_schema(instance, option, path))
    return errors


def extract_json_value(text: str) -> Tuple[Any, List[str]]:
    """Extract the first JSON value from a model response, fenced or raw."""
    stripped = text.strip()
    if not stripped:
        return None, ["Empty response"]
    try:
        return json.loads(stripped), []
    except Exception:
        pass
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL | re.IGNORECASE):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate), []
        except Exception:
            continue
    decoder = json.JSONDecoder()
    starts = [i for i, ch in enumerate(stripped) if ch in "{["]
    last_err = "No JSON value found"
    for start in starts:
        try:
            value, _end = decoder.raw_decode(stripped[start:])
            return value, []
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
    return None, [f"Could not parse JSON: {last_err}"]


@torch.inference_mode()
def generate_structured_json(
    model: Any,
    tokenizer: Any,
    prompt: str,
    schema: Dict[str, Any],
    *,
    system_prompt: Optional[str] = None,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    tokenizer_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Prompt the model for JSON matching ``schema`` and validate the output.

    ``history`` optionally supplies earlier conversation turns.  The final
    user turn is always ``prompt``; the KS AMC system prompt (or explicit
    ``system_prompt``) carries the JSON Schema instruction.
    """
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    base_system = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    system = (
        f"{base_system}\n\n"
        "Return ONLY one valid JSON value (no Markdown fences or explanation) "
        "that conforms to this JSON Schema:\n<json_schema>\n"
        f"{schema_text}\n</json_schema>"
    )
    messages = [dict(item) for item in (history or []) if isinstance(item, dict)]
    messages.append({"role": "user", "content": prompt})
    messages = normalize_messages(messages, system_prompt=system)
    result = generate_chat(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        tokenizer_path=tokenizer_path,
    )
    value, parse_errors = extract_json_value(result["response"])
    schema_errors = validate_json_schema(value, schema) if not parse_errors else []
    errors = parse_errors + schema_errors
    return {
        "valid": not errors,
        "data": value if not errors else None,
        "parsed_value": value,
        "errors": errors,
        "response": result["response"],
        "raw_text": result["response"],
        "prompt_tokens": result["prompt_tokens"],
        "tokens_generated": result["tokens_generated"],
        "time_seconds": result["time_seconds"],
        "tokens_per_second": result["tokens_per_second"],
    }


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------
def _tool_function_spec(tool: Dict[str, Any]) -> Dict[str, Any]:
    if "function" in tool and isinstance(tool["function"], dict):
        return tool["function"]
    return tool


def normalize_tool_definitions(
    tools: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Normalise tool specs into OpenAI/Qwen ``type=function`` definitions."""
    if not tools:
        return []
    normalized: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("Each tool definition must be a dict")
        spec = _tool_function_spec(tool)
        name = str(spec.get("name") or "").strip()
        if not name:
            raise ValueError(f"Tool definition missing name: {tool!r}")
        parameters = spec.get("parameters")
        if parameters is None:
            parameters = spec.get("input_schema")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(spec.get("description") or ""),
                    "parameters": parameters,
                },
            }
        )
    return normalized


def format_tool_call(name: str, arguments: Dict[str, Any]) -> str:
    payload = json.dumps(
        {"name": name, "arguments": arguments},
        ensure_ascii=False,
        separators=(", ", ": "),
    )
    return f"<tool_call>\n{payload}\n</tool_call>"


def _parse_gemma_string(text: str, pos: int) -> Tuple[str, int]:
    """Parse a Gemma quoted value (``<|"|>...<|"|>`` or JSON string)."""
    if text.startswith('<|"|>', pos):
        start = pos + len('<|"|>')
        end = text.find('<|"|>', start)
        if end < 0:
            raise ValueError("unterminated Gemma string delimiter")
        return text[start:end], end + len('<|"|>')
    if pos < len(text) and text[pos] == '"':
        try:
            value, end = json.JSONDecoder().raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid string literal: {exc}") from exc
        return str(value), end
    raise ValueError(f"expected string at position {pos}")


def _parse_gemma_value(text: str, pos: int) -> Tuple[Any, int]:
    """Parse one Gemma 4 tool-call argument value."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        raise ValueError("missing argument value")
    if text.startswith('<|"|>', pos) or text[pos] == '"':
        return _parse_gemma_string(text, pos)
    if text[pos] == "{":
        pos += 1
        out: Dict[str, Any] = {}
        while True:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text):
                raise ValueError("unterminated object")
            if text[pos] == "}":
                return out, pos + 1
            if text.startswith('<|"|>', pos) or text[pos] == '"':
                key, pos = _parse_gemma_string(text, pos)
            else:
                start = pos
                while pos < len(text) and text[pos] not in ":}":
                    pos += 1
                key = text[start:pos].strip()
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != ":":
                raise ValueError(f"expected ':' after object key {key!r}")
            pos += 1
            value, pos = _parse_gemma_value(text, pos)
            out[str(key)] = value
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == ",":
                pos += 1
                continue
            if pos < len(text) and text[pos] == "}":
                return out, pos + 1
            raise ValueError("expected ',' or '}' in object")
    if text[pos] == "[":
        pos += 1
        items: List[Any] = []
        while True:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text):
                raise ValueError("unterminated array")
            if text[pos] == "]":
                return items, pos + 1
            value, pos = _parse_gemma_value(text, pos)
            items.append(value)
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == ",":
                pos += 1
                continue
            if pos < len(text) and text[pos] == "]":
                return items, pos + 1
            raise ValueError("expected ',' or ']' in array")
    for literal, value in (("true", True), ("false", False), ("null", None)):
        if text.startswith(literal, pos):
            end = pos + len(literal)
            if end >= len(text) or text[end] in ",}] \t\r\n":
                return value, end
    match = re.match(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text[pos:])
    if match:
        raw = match.group(0)
        end = pos + len(raw)
        if end >= len(text) or text[end] in ",}] \t\r\n":
            return (float(raw) if any(c in raw for c in ".eE") else int(raw)), end
    # Bare (unquoted) scalar string: consume until structural delimiter.
    start = pos
    while pos < len(text) and text[pos] not in ",}]":
        pos += 1
    raw = text[start:pos].strip()
    if not raw:
        raise ValueError(f"empty argument value at position {start}")
    return raw, pos


def _parse_gemma_tool_call(block: str) -> Tuple[str, Dict[str, Any]]:
    """Parse the body of ``<|tool_call>call:name{...}<tool_call|>``."""
    body = block.strip()
    if body.startswith("call:"):
        body = body[len("call:"):]
    else:
        raise ValueError("missing 'call:' prefix in Gemma tool call")
    match = re.match(r"([A-Za-z_][A-Za-z0-9_.\-]*)", body)
    if not match:
        raise ValueError("missing function name in Gemma tool call")
    name = match.group(1)
    pos = match.end()
    while pos < len(body) and body[pos].isspace():
        pos += 1
    if pos >= len(body):
        return name, {}
    if body[pos] != "{":
        raise ValueError("expected '{' after Gemma tool-call function name")
    arguments, pos = _parse_gemma_value(body, pos)
    while pos < len(body) and body[pos].isspace():
        pos += 1
    if pos != len(body):
        raise ValueError("unexpected trailing content in Gemma tool call")
    if not isinstance(arguments, dict):
        raise ValueError("Gemma tool-call arguments must be an object")
    return name, arguments


def parse_tool_calls(
    text: str,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Parse Qwen ``<tool_call>`` blocks into OpenAI-style calls and validate."""
    function_schemas: Dict[str, Dict[str, Any]] = {}
    if tools:
        for tool in tools:
            spec = _tool_function_spec(tool)
            name = spec.get("name")
            if isinstance(name, str):
                function_schemas[name] = spec

    # Gemma 4 native tool calls: <|tool_call>call:name{args}<tool_call|>.
    text = text or ""
    gemma_blocks = GEMMA4_TOOL_CALL_RE.findall(text)
    if not gemma_blocks and "<|tool_call>" in text and "<tool_call>" not in text:
        marker = text.find("<|tool_call>")
        tail = text[marker + len("<|tool_call>"):].strip()
        if tail.endswith("<tool_call|>"):
            tail = tail[: -len("<tool_call|>")].strip()
        if tail:
            gemma_blocks = [tail]
    if gemma_blocks:
        gemma_calls: List[Dict[str, Any]] = []
        gemma_errors: List[str] = []
        for index, block in enumerate(gemma_blocks):
            try:
                name, arguments = _parse_gemma_tool_call(block)
            except ValueError as exc:
                gemma_errors.append(f"tool call {index}: {exc}")
                continue
            if function_schemas and name not in function_schemas:
                gemma_errors.append(
                    f"tool call {index}: unknown function {name!r}"
                )
                continue
            if tools and name in function_schemas:
                spec = function_schemas[name]
                params = spec.get("parameters") or spec.get("input_schema") or {}
                if isinstance(params, dict):
                    gemma_errors.extend(
                        f"tool call {index} ({name}): {err}"
                        for err in validate_json_schema(arguments, params)
                    )
            gemma_calls.append(
                {
                    "id": f"call_{index + 1}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        if not gemma_calls and not gemma_errors:
            gemma_errors.append("No Gemma tool call found")
        return {
            "valid": bool(gemma_calls) and not gemma_errors,
            "tool_calls": gemma_calls,
            "errors": gemma_errors,
            "raw_blocks": list(gemma_blocks),
            "used_tool_call_tags": True,
            "raw_json_fallback": False,
            "tool_call_format": "gemma4_native",
        }

    calls: List[Dict[str, Any]] = []
    errors: List[str] = []
    blocks = TOOL_CALL_RE.findall(text)
    used_tags = bool(blocks)
    raw_json_fallback = False
    if not blocks:
        # Accept a final unclosed block as a common small-model output, but
        # still try to parse its JSON object.
        marker = (text or "").find("<tool_call>")
        if marker >= 0:
            used_tags = True
            tail = text[marker + len("<tool_call>"):]
            value, parse_errors = extract_json_value(tail)
            if value is not None and not parse_errors:
                blocks = [json.dumps(value)]
        else:
            # Some small models emit the bare {"name":..., "arguments":...}
            # object without the XML wrapper.  Accept only a complete object
            # with no trailing continuation, and report that XML tags were not
            # used so callers can measure this fallback honestly.
            stripped = (text or "").strip()
            value, parse_errors = extract_json_value(stripped)
            trailing_error = None
            if not parse_errors and stripped.startswith("{"):
                try:
                    _, end = json.JSONDecoder().raw_decode(stripped)
                    if stripped[end:].strip():
                        trailing_error = (
                            "unexpected trailing content after raw JSON tool call"
                        )
                except json.JSONDecodeError:
                    trailing_error = "could not determine raw JSON tool-call boundary"
            if (
                not parse_errors
                and trailing_error is None
                and stripped.startswith("{")
                and isinstance(value, dict)
                and isinstance(value.get("name"), str)
                and isinstance(value.get("arguments", {}), (dict, str))
            ):
                blocks = [json.dumps(value)]
                raw_json_fallback = True
            elif trailing_error is not None:
                errors.append(trailing_error)
                # Expose the first well-formed object for callers/UIs, but the
                # overall result remains invalid because of the trailing text.
                if (
                    not parse_errors
                    and isinstance(value, dict)
                    and isinstance(value.get("name"), str)
                    and isinstance(value.get("arguments", {}), (dict, str))
                ):
                    blocks = [json.dumps(value)]

    for index, block in enumerate(blocks):
        block_text = block.strip()
        try:
            payload = json.loads(block_text)
        except Exception:
            value, parse_errors = extract_json_value(block_text)
            if parse_errors or value is None:
                errors.append(
                    f"tool call {index}: invalid JSON ({'; '.join(parse_errors) or 'parse error'})"
                )
                continue
            payload = value
        if not isinstance(payload, dict):
            errors.append(f"tool call {index}: JSON must be an object")
            continue
        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except Exception as exc:
                errors.append(
                    f"tool call {index}: arguments string is not valid JSON: {exc}"
                )
                continue
        if not isinstance(name, str) or not name:
            errors.append(f"tool call {index}: missing string 'name'")
            continue
        if not isinstance(arguments, dict):
            errors.append(f"tool call {index}: 'arguments' must be a JSON object")
            continue
        if function_schemas and name not in function_schemas:
            errors.append(f"tool call {index}: unknown function {name!r}")
            continue
        if tools and name in function_schemas:
            spec = function_schemas[name]
            params = spec.get("parameters") or spec.get("input_schema") or {}
            if isinstance(params, dict):
                errors.extend(
                    f"tool call {index} ({name}): {err}"
                    for err in validate_json_schema(arguments, params)
                )
        calls.append(
            {
                "id": f"call_{index + 1}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    if not calls and not errors:
        errors.append("No <tool_call> block found")
    return {
        "valid": bool(calls) and not errors,
        "tool_calls": calls,
        "errors": errors,
        "raw_blocks": blocks,
        "used_tool_call_tags": bool(used_tags and not raw_json_fallback),
        "raw_json_fallback": bool(raw_json_fallback),
        "tool_call_format": "qwen_xml",
    }


@torch.inference_mode()
def generate_with_tools(
    model: Any,
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    *,
    tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    tokenizer_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a reply with tool definitions; parse and optionally execute calls."""
    normalized_tools = normalize_tool_definitions(tools)
    result = generate_chat(
        model,
        tokenizer,
        messages,
        tools=normalized_tools,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        tokenizer_path=tokenizer_path,
    )
    parsed = parse_tool_calls(result["response"], tools=normalized_tools)
    tool_results: List[Dict[str, Any]] = []
    if tool_executor is not None:
        for call in parsed["tool_calls"]:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            try:
                output = tool_executor(name, args)
                tool_results.append(
                    {"tool_call_id": call["id"], "name": name, "result": output, "error": None}
                )
            except Exception as exc:  # noqa: BLE001 - report tool failure truthfully
                tool_results.append(
                    {"tool_call_id": call["id"], "name": name, "result": None, "error": str(exc)}
                )
    return {
        **result,
        "tools": normalized_tools,
        "tool_calls": parsed["tool_calls"],
        "tool_parse_valid": parsed["valid"],
        "tool_errors": parsed["errors"],
        "tool_used_tags": parsed["used_tool_call_tags"],
        "tool_raw_json_fallback": parsed["raw_json_fallback"],
        "tool_call_format": parsed.get("tool_call_format"),
        "tool_results": tool_results,
    }

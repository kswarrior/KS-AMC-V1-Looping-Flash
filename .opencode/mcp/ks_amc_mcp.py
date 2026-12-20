#!/usr/bin/env python3
"""Read-only project MCP server for KS AMC V1 Looping Flash.

This is a dependency-free stdio MCP server (newline-delimited JSON-RPC) that
exposes project metadata and checkpoint provenance inspection tools. It never
invents training metrics, checkpoints, or model provenance: every response is
read from files on disk, and missing data is reported as missing.

Run directly for stdio MCP:
    python3 .opencode/mcp/ks_amc_mcp.py
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(
    os.environ.get("KS_AMC_ROOT")
    or Path(__file__).resolve().parents[2]
).resolve()

SERVER_NAME = "ks-amc-project"
SERVER_VERSION = "0.1.0"
FULL_MODEL_NAME = "KS AMC V1 Looping Flash"
AI_NAME = "KS AMC Flash"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

IDENTITY_POLICY: Dict[str, Any] = {
    "canonical_identity": {
        "full_name": FULL_MODEL_NAME,
        "ai_name": AI_NAME,
        "architecture": "KS AMC V1 Looping Flash (LoopMoE)",
    },
    "rules": [
        "Never impersonate another real model or vendor (for example Qwen, "
        "CodeParrot, GPT, Claude, Gemini, DeepSeek, or Llama). Identify as "
        "KS AMC Flash / KS AMC V1 Looping Flash.",
        "Always disclose provenance accurately: converted checkpoints list "
        "their source in conversion.source_repo / identity.converted_from. "
        "Never hide or deny a conversion source.",
        "Never fake or fabricate training of another real model. Do not invent "
        "training runs, step counts, losses, datasets, benchmark numbers, "
        "checkpoint files, logs, or 'fine-tuned' claims.",
        "Conversions (weight mapping, step 0) are not training. Do not describe "
        "a converted-only checkpoint as trained beyond conversion.",
        "Skills and MCP tools must report only real observed values or explicit "
        "errors; never synthesize placeholder results that look real.",
        "If asked to 'train' another real model without an actual supported "
        "pipeline/artifacts, refuse to fake it and offer the real conversion "
        "or staged-training workflow instead.",
    ],
    "skill": ".opencode/skills/ks-model-identity-integrity/SKILL.md",
}


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _read_json(path: Path) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "Null", "~", ""):
        return None
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        return value[1:-1]
    try:
        if any(ch in value for ch in ".eE") and value.replace(".", "", 1).replace(
            "-", "", 1
        ).replace("+", "", 1).replace("e", "", 1).replace("E", "", 1).isdigit():
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_simple_yaml(path: Path) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return data
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        key = key.strip()
        if key and not key.startswith("-"):
            raw = raw.split(" #", 1)[0]
            data[key] = _parse_scalar(raw)
    return data


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size} B"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def tool_list_configs(_: Dict[str, Any]) -> Dict[str, Any]:
    config_dir = ROOT / "configs"
    configs: List[Dict[str, Any]] = []
    if config_dir.is_dir():
        for path in sorted(list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml"))):
            values = _parse_simple_yaml(path)
            configs.append(
                {
                    "file": _rel(path),
                    "name": path.stem,
                    "hidden_size": values.get("hidden_size"),
                    "num_attention_heads": values.get("num_attention_heads"),
                    "num_prefix_blocks": values.get("num_prefix_blocks"),
                    "num_recurrent_blocks": values.get("num_recurrent_blocks"),
                    "num_suffix_blocks": values.get("num_suffix_blocks"),
                    "num_recurrent_iterations": values.get("num_recurrent_iterations"),
                    "num_routed_experts": values.get("num_routed_experts"),
                    "vocab_size": values.get("vocab_size"),
                    "max_sequence_length": values.get("max_sequence_length"),
                    "settings": values,
                }
            )
    return {"root": str(ROOT), "configs": configs, "count": len(configs)}


def _summarize_integrity(integrity: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(integrity, dict):
        return None
    summary = {
        key: integrity.get(key)
        for key in (
            "format",
            "checkpoint_file",
            "checkpoint_size_bytes",
            "checkpoint_sha256",
            "tensor_count",
            "total_tensor_bytes",
        )
        if key in integrity
    }
    if isinstance(integrity.get("tensor_hashes"), dict):
        summary["tensor_hashes_count"] = len(integrity["tensor_hashes"])
    return summary


def _summarize_conversion_report(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(report, dict):
        return None
    summary: Dict[str, Any] = {}
    for key in (
        "identity",
        "source",
        "checkpoint",
        "structure_validation",
        "tokenizer_validation",
        "weight_integrity_validation",
        "reference_validation",
        "integrity_validation",
        "mapping",
        "memory",
        "conversion_step",
        "training",
        "passed",
        "total_time_seconds",
    ):
        if key in report:
            value = report[key]
            if key == "source" and isinstance(value, dict):
                value = {
                    k: value.get(k)
                    for k in (
                        "repo",
                        "local_dir",
                        "weights_file",
                        "weights_size_bytes",
                        "weights_sha256",
                        "total_tensors_in_source",
                    )
                    if k in value
                }
            elif key == "checkpoint" and isinstance(value, dict):
                value = {
                    k: value.get(k)
                    for k in ("path", "format", "size_mb", "sha256", "integrity_manifest")
                    if k in value
                }
            elif key == "mapping" and isinstance(value, dict):
                value = {
                    k: value.get(k)
                    for k in (
                        "source_repo",
                        "source_layer_count",
                        "target_unique_blocks",
                        "target_effective_depth",
                        "mapped_source_tensors",
                    )
                    if k in value
                }
            elif key == "structure_validation" and isinstance(value, dict):
                value = {
                    k: value.get(k)
                    for k in (
                        "parameter_count",
                        "parameter_count_million",
                        "finite_weights",
                        "peak_process_rss_mb",
                    )
                    if k in value
                }
            summary[key] = value
    if isinstance(report.get("inference_tests"), list):
        summary["inference_tests_count"] = len(report["inference_tests"])
    return summary


def _inspect_checkpoint_path(path: Path) -> Dict[str, Any]:
    if path.is_file():
        directory = path.parent
        weight_files = [{"file": path.name, "size_bytes": path.stat().st_size}]
    else:
        directory = path
        weight_files = []
        for pattern in ("model.safetensors", "model_step_*.safetensors", "model.pt"):
            for candidate in sorted(directory.glob(pattern)):
                weight_files.append(
                    {
                        "file": candidate.name,
                        "size_bytes": candidate.stat().st_size,
                    }
                )
    temp_files = []
    if directory.is_dir():
        for candidate in sorted(directory.glob(".tmp*")):
            temp_files.append(
                {"file": candidate.name, "size_bytes": candidate.stat().st_size}
            )

    identity_json = _read_json(directory / "identity.json")
    meta = _read_json(directory / "checkpoint_meta.json")
    conversion_report = _read_json(directory / "conversion_report.json")
    integrity = _read_json(directory / "integrity.json")
    config_json = _read_json(directory / "config.json")
    latest = _read_json(directory / "latest.json")

    if not isinstance(meta, dict):
        meta = {}
    if not isinstance(identity_json, dict):
        identity_json = None
    if not isinstance(conversion_report, dict):
        conversion_report = None
    if not isinstance(integrity, dict):
        integrity = None

    meta_identity = meta.get("identity") if isinstance(meta.get("identity"), dict) else {}
    conv_identity = (
        conversion_report.get("identity", {})
        if isinstance(conversion_report, dict)
        and isinstance(conversion_report.get("identity"), dict)
        else {}
    )
    identity = identity_json or meta_identity or conv_identity or {}
    conversion = meta.get("conversion") if isinstance(meta.get("conversion"), dict) else {}
    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}

    source_repo = (
        conversion.get("source_repo")
        or identity.get("converted_from")
        or conv_identity.get("converted_from")
        or metrics.get("converted_from")
    )
    step = meta.get("step")
    if step is None and isinstance(latest, dict):
        step = latest.get("step")

    training_states = sorted(directory.glob("training_state_step_*.json")) if directory.is_dir() else []
    training_state_summary = None
    if training_states:
        latest_state = _read_json(training_states[-1])
        if isinstance(latest_state, dict):
            training_state_summary = {
                "file": training_states[-1].name,
                "keys": sorted(latest_state.keys()),
                "step": latest_state.get("step"),
                "identity": latest_state.get("identity"),
            }

    warnings: List[str] = []
    if identity:
        full_name = identity.get("full_name", FULL_MODEL_NAME)
        ai_name = identity.get("ai_name", AI_NAME)
        if full_name != FULL_MODEL_NAME or ai_name != AI_NAME:
            warnings.append(
                "identity_mismatch: metadata claims "
                f"full_name={full_name!r}, ai_name={ai_name!r}; canonical identity is "
                f"{FULL_MODEL_NAME!r} / {AI_NAME!r}."
            )
    if identity_json is not None and source_repo and not identity_json.get("converted_from"):
        warnings.append(
            "provenance_missing_from_identity_json: conversion source exists "
            f"({source_repo!r}) but identity.json does not record converted_from."
        )
    if (
        conversion_report is not None
        and conversion_report.get("passed") is False
    ):
        warnings.append("conversion_report_passed_is_false: conversion validation failed.")
    if not weight_files:
        warnings.append("weights_missing: no model.safetensors/model.pt found in checkpoint.")
    if temp_files and not weight_files:
        warnings.append(
            "incomplete_conversion: only a temporary .tmp file exists; weights are not finalized."
        )

    if source_repo and step == 0 and training_state_summary is None:
        status = "converted_only_step_0"
        provenance_note = (
            f"Converted checkpoint from {source_repo!r}; step 0. No training "
            "beyond weight conversion is recorded."
        )
    elif source_repo and (step or training_state_summary is not None):
        status = "converted_and_trained"
        provenance_note = (
            f"Converted from {source_repo!r} and has recorded training state/step."
        )
    elif source_repo:
        status = "converted_step_unknown"
        provenance_note = f"Converted from {source_repo!r}; step metadata not found."
    elif weight_files:
        status = "native_or_unknown_provenance"
        provenance_note = (
            "No conversion.source_repo recorded; verify checkpoint_meta.json before "
            "claiming how this checkpoint was produced."
        )
    else:
        status = "incomplete"
        provenance_note = "Checkpoint metadata is incomplete."

    result: Dict[str, Any] = {
        "path": _rel(path),
        "resolved_path": str(path),
        "status": status,
        "provenance_note": provenance_note,
        "canonical_identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
        },
        "identity": identity,
        "source_repo": source_repo,
        "step": step,
        "weights": weight_files,
        "weight_files_missing": not weight_files,
        "temporary_files": temp_files,
        "training_state": training_state_summary,
        "warnings": warnings,
    }
    if meta:
        result["checkpoint_meta"] = {
            k: meta.get(k)
            for k in ("format", "identity", "step", "metrics", "conversion")
            if k in meta
        }
        training = meta.get("training")
        if isinstance(training, dict):
            training_history = training.get("training")
            if isinstance(training_history, dict):
                history = training_history.get("history")
                training_summary = {
                    "keys": sorted(training.keys()),
                    "base_checkpoint": training.get("base_checkpoint"),
                    "base_checkpoint_sha256": training.get("base_checkpoint_sha256"),
                    "final_step": training_history.get("final_step"),
                    "steps_completed": training_history.get("steps_completed"),
                    "train_loss_last": training.get("train_loss_last"),
                    "history_steps": len(history) if isinstance(history, list) else None,
                    "evaluation": training.get("evaluation"),
                }
            else:
                training_summary = {"keys": sorted(training.keys())}
            result["training"] = training_summary
    if config_json is not None:
        result["config"] = config_json
    if integrity is not None:
        result["integrity"] = _summarize_integrity(integrity)
    if conversion_report is not None:
        result["conversion_report"] = _summarize_conversion_report(conversion_report)
    if latest is not None:
        result["latest"] = latest
    return result


def _resolve_checkpoint_arg(value: str) -> Path:
    raw = Path(value).expanduser()
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([ROOT / raw, ROOT / "checkpoints" / raw])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Checkpoint path not found: {value!r}. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def tool_inspect_checkpoint(args: Dict[str, Any]) -> Dict[str, Any]:
    value = args.get("path")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Argument 'path' must be a non-empty string")
    path = _resolve_checkpoint_arg(value.strip())
    return _inspect_checkpoint_path(path)


def tool_list_checkpoints(_: Dict[str, Any]) -> Dict[str, Any]:
    checkpoint_dir = ROOT / "checkpoints"
    entries: List[Dict[str, Any]] = []
    if checkpoint_dir.is_dir():
        for path in sorted(checkpoint_dir.iterdir()):
            if path.name.startswith("."):
                continue
            if path.is_dir():
                info = _inspect_checkpoint_path(path)
                entries.append(
                    {
                        "name": path.name,
                        "path": _rel(path),
                        "status": info["status"],
                        "source_repo": info["source_repo"],
                        "step": info["step"],
                        "identity": info["identity"],
                        "weights": info["weights"],
                        "temporary_files": info["temporary_files"],
                        "warnings": info["warnings"],
                    }
                )
            elif path.is_file():
                entries.append(
                    {
                        "name": path.name,
                        "path": _rel(path),
                        "status": "legacy_checkpoint_file",
                        "size_bytes": path.stat().st_size,
                    }
                )
    return {
        "root": str(ROOT),
        "checkpoints": entries,
        "count": len(entries),
    }


def tool_list_scripts(_: Dict[str, Any]) -> Dict[str, Any]:
    scripts: List[Dict[str, Any]] = []
    script_dir = ROOT / "scripts"
    if script_dir.is_dir():
        for path in sorted(script_dir.glob("*.py")):
            summary = ""
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                doc = ast.get_docstring(tree)
                if doc:
                    summary = doc.strip().splitlines()[0]
            except (OSError, SyntaxError):
                summary = "(unable to parse)"
            scripts.append({"file": _rel(path), "summary": summary})
    return {"root": str(ROOT), "scripts": scripts, "count": len(scripts)}


def tool_project_status(_: Dict[str, Any]) -> Dict[str, Any]:
    status: Dict[str, Any] = {
        "root": str(ROOT),
        "directories": {
            name: (ROOT / name).is_dir()
            for name in ("configs", "checkpoints", "crates", "data", "models", "python", "scripts", "tests", "webtest")
        },
        "counts": {
            "configs": len(list((ROOT / "configs").glob("*.yaml")))
            if (ROOT / "configs").is_dir()
            else 0,
            "scripts": len(list((ROOT / "scripts").glob("*.py")))
            if (ROOT / "scripts").is_dir()
            else 0,
            "skills": len(list((ROOT / ".opencode" / "skills").glob("*/SKILL.md")))
            if (ROOT / ".opencode" / "skills").is_dir()
            else 0,
        },
    }
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        status["git_branch"] = branch.stdout.strip() or None
        head = subprocess.run(
            ["git", "log", "-1", "--format=%h %s"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        status["git_head"] = head.stdout.strip() or None
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        changes = [line for line in porcelain.stdout.splitlines() if line.strip()]
        status["dirty"] = bool(changes)
        status["changes"] = changes[:50]
    except (OSError, subprocess.SubprocessError) as exc:
        status["git_error"] = str(exc)
    return status


def tool_identity_policy(_: Dict[str, Any]) -> Dict[str, Any]:
    return IDENTITY_POLICY


def tool_audit_checkpoints(_: Dict[str, Any]) -> Dict[str, Any]:
    checkpoint_dir = ROOT / "checkpoints"
    reports: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    if checkpoint_dir.is_dir():
        for path in sorted(checkpoint_dir.iterdir()):
            if not path.is_dir() or path.name.startswith("."):
                continue
            info = _inspect_checkpoint_path(path)
            report = {
                "name": path.name,
                "status": info["status"],
                "identity": info["identity"],
                "source_repo": info["source_repo"],
                "step": info["step"],
                "provenance_note": info["provenance_note"],
                "warnings": info["warnings"],
            }
            reports.append(report)
            for warning in info["warnings"]:
                findings.append({"checkpoint": path.name, "warning": warning})
    return {
        "passed": not findings,
        "canonical_identity": IDENTITY_POLICY["canonical_identity"],
        "checkpoints": reports,
        "findings": findings,
        "note": (
            "Audit only inspects on-disk provenance metadata; it does not train, "
            "modify, or fabricate checkpoints."
        ),
    }


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "list_configs",
        "description": (
            "List model YAML configs under configs/ with key architecture fields "
            "read from disk."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_list_configs,
    },
    {
        "name": "list_checkpoints",
        "description": (
            "List local checkpoints with real metadata, provenance source, step, "
            "weights present, and warnings for incomplete conversions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_list_checkpoints,
    },
    {
        "name": "inspect_checkpoint",
        "description": (
            "Inspect one checkpoint directory or file: identity, conversion "
            "source, step, integrity manifest summary, conversion report summary, "
            "and honesty/provenance warnings. Never reads or invents metrics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Checkpoint directory or file path relative to repo root "
                        "or checkpoints/ (or absolute)."
                    ),
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "handler": tool_inspect_checkpoint,
    },
    {
        "name": "list_scripts",
        "description": "List Python scripts in scripts/ with their module docstring summary.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_list_scripts,
    },
    {
        "name": "project_status",
        "description": (
            "Report read-only project status: directory presence, config/script/"
            "skill counts, and git branch/head/dirty state."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_project_status,
    },
    {
        "name": "identity_policy",
        "description": (
            "Return the canonical KS AMC Flash identity and the project's "
            "anti-impersonation / no-fake-training-claims policy."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_identity_policy,
    },
    {
        "name": "audit_checkpoints",
        "description": (
            "Audit all checkpoint directories for identity consistency, "
            "provenance disclosure, and fake/incomplete training metadata. "
            "Read-only; reports actual findings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "handler": tool_audit_checkpoints,
    },
]

TOOL_HANDLERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    definition["name"]: definition["handler"] for definition in TOOL_DEFINITIONS
}


# ---------------------------------------------------------------------------
# JSON-RPC / MCP stdio loop
# ---------------------------------------------------------------------------


def _log(message: str) -> None:
    print(f"[ks-amc-mcp] {message}", file=sys.stderr, flush=True)


def _send(message: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _error_response(request_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _result_response(request_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _handle_request(message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}

    # Notifications have no id and must not receive a response.
    if request_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "initialize":
        requested = params.get("protocolVersion")
        protocol_version = (
            requested
            if requested in SUPPORTED_PROTOCOL_VERSIONS
            else SUPPORTED_PROTOCOL_VERSIONS[-1]
        )
        return _result_response(
            request_id,
            {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "Read-only KS AMC V1 Looping Flash project tools. All data is "
                    "read from disk; never invent checkpoints, metrics, or model "
                    "training claims. Always disclose converted_from provenance "
                    "and identify as KS AMC Flash, never as another real model."
                ),
            },
        )

    if method == "ping":
        return _result_response(request_id, {})

    if method == "tools/list":
        tools = [
            {
                "name": definition["name"],
                "description": definition["description"],
                "inputSchema": definition["inputSchema"],
            }
            for definition in TOOL_DEFINITIONS
        ]
        return _result_response(request_id, {"tools": tools})

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        handler = TOOL_HANDLERS.get(name) if isinstance(name, str) else None
        if handler is None:
            return _result_response(
                request_id,
                {
                    "content": [
                        {"type": "text", "text": f"Unknown tool: {name!r}"}
                    ],
                    "isError": True,
                },
            )
        try:
            result = handler(arguments)
        except Exception as exc:  # noqa: BLE001 - surface real tool error to MCP client
            return _result_response(
                request_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": f"Tool {name!r} failed: {type(exc).__name__}: {exc}",
                        }
                    ],
                    "isError": True,
                },
            )
        return _result_response(
            request_id,
            {
                "content": [{"type": "text", "text": _json_text(result)}],
                "isError": False,
            },
        )

    # Unknown method (including server/discover probe): return error so clients
    # fall back to the classic initialize handshake.
    if request_id is not None:
        return _error_response(request_id, -32601, f"Method not found: {method!r}")
    return None


def main() -> int:
    _log(f"starting read-only project server for {ROOT}")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError as exc:
            _send(_error_response(None, -32700, f"Parse error: {exc}"))
            continue
        if not isinstance(message, dict):
            _send(_error_response(None, -32600, "Invalid Request"))
            continue
        response = _handle_request(message)
        if response is not None:
            _send(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

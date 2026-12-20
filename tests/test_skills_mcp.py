"""Tests for project skills, MCP configuration, and the read-only MCP server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / ".opencode" / "mcp" / "ks_amc_mcp.py"
EXPECTED_SKILLS = {
    "ks-data-pipeline",
    "ks-inference-webui",
    "ks-model-conversion",
    "ks-model-identity-integrity",
    "ks-staged-training",
    "ks-verify-and-test",
}


def _mcp_exchange(messages, root=None):
    env = os.environ.copy()
    if root is not None:
        env["KS_AMC_ROOT"] = str(root)
    proc = subprocess.run(
        [sys.executable, str(SERVER)],
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"MCP server exited {proc.returncode}: stderr={proc.stderr!r}"
        )
    responses = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if "id" in payload:
            responses[payload["id"]] = payload
    return responses, proc.stderr


def _tool_call(request_id, name, arguments=None):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }


def _text_payload(response):
    result = response["result"]
    if result.get("isError"):
        raise AssertionError(f"Tool failed: {result}")
    return json.loads(result["content"][0]["text"])


class SkillsAndMcpConfigTests(unittest.TestCase):
    def test_opencode_config_declares_project_mcp_servers(self):
        config = json.loads((ROOT / "opencode.json").read_text(encoding="utf-8"))
        self.assertEqual(config.get("$schema"), "https://opencode.ai/config.json")
        servers = config["mcp"]["servers"]
        self.assertIn("ks-amc", servers)
        self.assertIn("context7", servers)
        self.assertEqual(servers["ks-amc"]["type"], "local")
        command = servers["ks-amc"]["command"]
        self.assertIn(str(SERVER.relative_to(ROOT)), command[1])
        self.assertTrue(SERVER.is_file())
        self.assertEqual(servers["context7"]["type"], "remote")
        self.assertTrue(servers["context7"]["url"].startswith("https://"))

    def test_all_expected_skills_have_frontmatter_and_descriptions(self):
        skills_dir = ROOT / ".opencode" / "skills"
        found = {
            path.parent.name
            for path in skills_dir.glob("*/SKILL.md")
        }
        self.assertTrue(EXPECTED_SKILLS.issubset(found), f"found={found}")
        for skill_id in EXPECTED_SKILLS:
            text = (skills_dir / skill_id / "SKILL.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), skill_id)
            frontmatter = text.split("---", 2)[1]
            self.assertIn("name:", frontmatter, skill_id)
            self.assertIn("description:", frontmatter, skill_id)

    def test_identity_integrity_policy_is_documented(self):
        identity_skill = (
            ROOT
            / ".opencode"
            / "skills"
            / "ks-model-identity-integrity"
            / "SKILL.md"
        ).read_text(encoding="utf-8")
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for text in (identity_skill, agents):
            self.assertIn("KS AMC Flash", text)
            self.assertIn("Never impersonate another real model", text)
            self.assertIn("Never fake training of other real models", text)
            self.assertIn("converted_from", text)


class McpServerProtocolTests(unittest.TestCase):
    def test_initialize_and_tools_list(self):
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "server/discover"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        ]
        responses, _ = _mcp_exchange(messages)
        init = responses[1]["result"]
        self.assertEqual(init["serverInfo"]["name"], "ks-amc-project")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual(responses[2]["error"]["code"], -32601)
        tool_names = {tool["name"] for tool in responses[3]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "list_configs",
                "list_checkpoints",
                "inspect_checkpoint",
                "list_scripts",
                "project_status",
                "identity_policy",
                "audit_checkpoints",
            },
        )

    def test_tool_calls_read_real_project_data(self):
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
            _tool_call(2, "identity_policy"),
            _tool_call(3, "list_configs"),
            _tool_call(4, "project_status"),
            _tool_call(5, "list_scripts"),
            _tool_call(6, "not_a_tool"),
        ]
        responses, _ = _mcp_exchange(messages)
        policy = _text_payload(responses[2])
        self.assertEqual(policy["canonical_identity"]["full_name"], "KS AMC V1 Looping Flash")
        self.assertEqual(policy["canonical_identity"]["ai_name"], "KS AMC Flash")
        joined_rules = " ".join(policy["rules"]).lower()
        self.assertIn("never impersonate", joined_rules)
        self.assertIn("never fake", joined_rules)

        configs = _text_payload(responses[3])
        self.assertGreaterEqual(configs["count"], 4)
        self.assertTrue(
            any(c["name"] == "codeparrot_small_multi_loopmoe" for c in configs["configs"])
        )
        status = _text_payload(responses[4])
        self.assertEqual(Path(status["root"]).resolve(), ROOT.resolve())
        scripts = _text_payload(responses[5])
        script_files = {s["file"] for s in scripts["scripts"]}
        self.assertIn("scripts/verify_checkpoint.py", script_files)
        self.assertTrue(responses[6]["result"]["isError"])

    def test_audit_flags_impersonation_and_fake_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoints = root / "checkpoints"
            good = checkpoints / "good"
            bad = checkpoints / "impersonator"
            partial = checkpoints / "partial"
            for directory in (good, bad, partial):
                directory.mkdir(parents=True)

            (good / "identity.json").write_text(
                json.dumps(
                    {
                        "full_name": "KS AMC V1 Looping Flash",
                        "ai_name": "KS AMC Flash",
                        "converted_from": "codeparrot/codeparrot-small-multi",
                    }
                ),
                encoding="utf-8",
            )
            (good / "checkpoint_meta.json").write_text(
                json.dumps(
                    {
                        "identity": {
                            "full_name": "KS AMC V1 Looping Flash",
                            "ai_name": "KS AMC Flash",
                        },
                        "step": 0,
                        "conversion": {
                            "source_repo": "codeparrot/codeparrot-small-multi"
                        },
                    }
                ),
                encoding="utf-8",
            )
            (good / "model.safetensors").write_bytes(b"placeholder")

            (bad / "identity.json").write_text(
                json.dumps(
                    {
                        "full_name": "Qwen2.5-Coder-0.5B-Instruct",
                        "ai_name": "Qwen",
                    }
                ),
                encoding="utf-8",
            )
            (bad / "checkpoint_meta.json").write_text(
                json.dumps(
                    {
                        "step": 0,
                        "conversion": {"source_repo": "Qwen/Qwen2.5-Coder-0.5B-Instruct"},
                    }
                ),
                encoding="utf-8",
            )
            (bad / "model.safetensors").write_bytes(b"placeholder")

            (partial / ".tmpABC").write_bytes(b"partial")

            responses, _ = _mcp_exchange(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2024-11-05"},
                    },
                    _tool_call(2, "audit_checkpoints"),
                    _tool_call(3, "inspect_checkpoint", {"path": "good"}),
                    _tool_call(
                        4, "inspect_checkpoint", {"path": "impersonator"}
                    ),
                ],
                root=root,
            )
            audit = _text_payload(responses[2])
            self.assertFalse(audit["passed"])
            self.assertTrue(
                any(
                    finding["checkpoint"] == "impersonator"
                    and "identity_mismatch" in finding["warning"]
                    for finding in audit["findings"]
                )
            )
            self.assertTrue(
                any(
                    finding["checkpoint"] == "partial"
                    and "incomplete_conversion" in finding["warning"]
                    for finding in audit["findings"]
                )
            )
            good_info = _text_payload(responses[3])
            self.assertEqual(good_info["status"], "converted_only_step_0")
            self.assertEqual(good_info["warnings"], [])
            self.assertIn("No training beyond weight conversion", good_info["provenance_note"])
            bad_info = _text_payload(responses[4])
            self.assertTrue(
                any("identity_mismatch" in warning for warning in bad_info["warnings"])
            )


if __name__ == "__main__":
    unittest.main()

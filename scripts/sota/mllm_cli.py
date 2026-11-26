"""Subscription CLI backends for ``mllm_detect.py``: one image + one prompt in, one text answer
out, no tool, no agent loop.

- ``claude_call``: Claude Code headless (``claude -p --tools ""``), Anthropic subscription.
- ``codex_call``: ``codex exec`` (OpenAI subscription, gpt-5.6-sol by default). Codex keeps a
  shell tool even in read-only mode, so each call runs in a fresh empty directory and its JSON
  event log is audited: any item other than a reasoning / agent message (command execution,
  file change, MCP / web tool call...) voids the answer (``RuntimeError``, retried by the caller).

Both return ``(answer, finish, usage, audit)``: ``usage`` has ``input_tokens`` (incl. cache read
and creation), ``output_tokens`` and ``usd_equiv`` (Claude's API-list ``total_cost_usd``; None for
codex), plus the raw usage dict; ``audit`` records what the sandbox check saw.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

CLAUDE = os.environ.get(
    "CLAUDE_CODE_EXECPATH",
    "/lustre/work/pdl16831/udlf0da1f/.vscode-server/extensions/"
    "anthropic.claude-code-2.1.327-linux-x64/resources/native-binary/claude",
)
CODEX = shutil.which("codex") or str(Path.home() / ".local/bin/codex")
TMP = Path(os.environ.get("RFVL_CLI_TMP", "/tmp"))  # outside every repo: no AGENTS.md / CLAUDE.md
CODEX_ALLOWED_ITEMS = {"reasoning", "agent_message"}


def _run(cmd: list[str], stdin: str, cwd: str, timeout: int) -> list[dict]:
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    events = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not events:
        raise RuntimeError(f"exit {p.returncode}, no JSON events: {p.stderr[-300:]}")
    return events


def claude_call(
    model: str, system: str, text: str, b64: str, timeout: int = 900, effort: str | None = None
) -> tuple[str, str, dict, dict]:
    msg = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {"type": "text", "text": text},
            ],
        },
    }
    cmd = [
        CLAUDE, "-p", "--model", model, "--tools", "", "--system-prompt", system,
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
    ]  # fmt: skip
    if effort:
        cmd += ["--effort", effort]
    with tempfile.TemporaryDirectory(dir=TMP, prefix="rfvl_cl_") as cwd:
        events = _run(cmd, json.dumps(msg) + "\n", cwd, timeout)
    init = next((e for e in events if e.get("type") == "system"), {})
    res = next((e for e in events if e.get("type") == "result"), None)
    tool_uses = [
        c.get("name")
        for e in events
        if e.get("type") == "assistant"
        for c in e.get("message", {}).get("content", [])
        if c.get("type") == "tool_use"
    ]
    audit = {
        "tools": init.get("tools"),
        "mcp_servers": init.get("mcp_servers"),
        "model": init.get("model"),
        "tool_uses": tool_uses,
        "num_turns": res.get("num_turns") if res else None,
    }
    if init.get("tools") or init.get("mcp_servers") or tool_uses:
        raise RuntimeError(f"sandbox violation: {audit}")
    if res is None or res.get("is_error"):
        raise RuntimeError(f"no result: {str(res)[:300]}")
    u = res.get("usage", {})
    usage = {
        "input_tokens": u.get("input_tokens", 0)
        + u.get("cache_read_input_tokens", 0)
        + u.get("cache_creation_input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "usd_equiv": res.get("total_cost_usd"),
        "raw": {k: u.get(k) for k in ("input_tokens", "cache_read_input_tokens",
                                       "cache_creation_input_tokens", "output_tokens")},
    }  # fmt: skip
    finish = res.get("stop_reason") or res.get("subtype", "")
    return res.get("result", ""), "length" if finish == "max_tokens" else finish, usage, audit


def codex_call(
    model: str, text: str, b64: str, effort: str = "medium", timeout: int = 1200
) -> tuple[str, str, dict, dict]:
    with tempfile.TemporaryDirectory(dir=TMP, prefix="rfvl_cx_") as tmp:
        work = Path(tmp) / "work"  # the agent's cwd: empty
        work.mkdir()
        img = Path(tmp) / "image.jpg"
        img.write_bytes(base64.b64decode(b64))
        cmd = [
            CODEX, "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
            "--ignore-rules", "--disable", "memories", "--sandbox", "read-only", "--json",
            "-m", model, "-c", f"model_reasoning_effort={effort}", "-c", 'web_search="disabled"',
            "-C", str(work), "-i", str(img), "-",
        ]  # fmt: skip
        events = _run(cmd, text, str(work), timeout)
    items = [e.get("item", {}) for e in events if e.get("type") == "item.completed"]
    kinds = [it.get("type") or it.get("item_type") for it in items]
    bad = [k for k in kinds if k not in CODEX_ALLOWED_ITEMS]
    started_bad = [
        (e.get("item", {}).get("type"))
        for e in events
        if e.get("type") == "item.started"
        and e.get("item", {}).get("type") not in CODEX_ALLOWED_ITEMS
    ]
    audit = {"items": kinds, "violations": bad + started_bad}
    if bad or started_bad:
        raise RuntimeError(f"sandbox violation (void): {audit}")
    done = [e for e in events if e.get("type") == "turn.completed"]
    if not done:
        err = [e for e in events if e.get("type") in ("error", "turn.failed")]
        raise RuntimeError(f"no turn.completed: {str(err)[:300]}")
    u = done[-1].get("usage", {})
    answer = "".join(it.get("text", "") for it in items if it.get("type") == "agent_message")
    usage = {
        "input_tokens": u.get("input_tokens", 0),  # includes cached_input_tokens
        "output_tokens": u.get("output_tokens", 0),
        "usd_equiv": None,
        "raw": u,
    }
    return answer, "stop", usage, audit

"""PreToolUse hook of the builder sessions (p40_builder): the structural guard of Claude Code's
built-in tools. Standard library only, Python 3.9 compatible (run as ``python3 -I hook.py
POLICY_JSON`` by Claude Code on the login node; the policy file lives outside the sandbox).

For every tool call Claude Code pipes ``{"tool_name", "tool_input", ...}`` on stdin; the hook
prints a permission decision and appends one line to the policy's ``hook_log``:

- file tools (Read, Write, Edit, MultiEdit, NotebookEdit, Glob, Grep): allowed only when the
  realpath of every path argument (symlinks resolved, relative paths taken from the sandbox) is
  inside the sandbox; Glob / Grep patterns may not be absolute nor contain "..";
- WebFetch: denied on blocked hosts (and their sub-domains) and URL regexes;
- WebSearch: denied when the query (or an allowed_domains entry) matches a blocked regex / host;
- TodoWrite and the builder's MCP tools (``mcp__b__*``, which enforce their own checks): allowed;
- anything else: denied.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from urllib.parse import urlsplit

FILE_TOOLS = {
    "Read": ["file_path"],
    "Write": ["file_path"],
    "Edit": ["file_path"],
    "MultiEdit": ["file_path"],
    "NotebookEdit": ["notebook_path"],
    "Glob": ["path"],
    "Grep": ["path"],
}
ALWAYS = {"TodoWrite"}


def inside(path: str, root: str) -> bool:
    real = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
    return real == root or real.startswith(root + os.sep)


def host_blocked(url: str, hosts: list) -> bool:
    try:
        h = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return True
    return any(h == b or h.endswith("." + b) for b in hosts)


def url_blocked(url: str, pol: dict) -> str:
    if not re.match(r"^https?://", url or "", re.I):
        return "only http(s) URLs"
    if host_blocked(url, pol["blocked_hosts"]):
        return "blocked host"
    for rx in pol["blocked_url_regex"]:
        if re.search(rx, url, re.I):
            return "blocked URL pattern"
    return ""


def decide(tool: str, inp: dict, pol: dict) -> str:
    """'' = allow, else the reason of the denial."""
    root = pol["sandbox"]
    if tool in ALWAYS or tool.startswith("mcp__b__"):
        return ""
    if tool in FILE_TOOLS:
        for key in FILE_TOOLS[tool]:
            p = inp.get(key)
            if p is None and tool in ("Glob", "Grep"):
                continue  # default = cwd = the sandbox
            if not isinstance(p, str) or not inside(p, root):
                return f"{key} outside the sandbox"
        key = {"Glob": "pattern", "Grep": "glob"}.get(tool)  # Grep's "pattern" is a regex
        pat = inp.get(key) if key else None
        if isinstance(pat, str) and (pat.startswith(("/", "~")) or ".." in pat):
            return f"{key} must be relative to the sandbox, without '..'"
        return ""
    if tool == "WebFetch":
        why = url_blocked(str(inp.get("url", "")), pol)
        return f"WebFetch denied: {why}" if why else ""
    if tool == "WebSearch":
        q = str(inp.get("query", ""))
        for rx in pol["blocked_query_regex"]:
            if re.search(rx, q, re.I):
                return "WebSearch denied: query names a blocked source"
        for d in inp.get("allowed_domains") or []:
            if host_blocked("https://" + str(d).lstrip("."), pol["blocked_hosts"]):
                return "WebSearch denied: blocked domain"
        return ""
    return f"tool {tool} is not available in this sandbox"


def main() -> None:
    pol = json.loads(open(sys.argv[1]).read())
    pol["sandbox"] = os.path.realpath(pol["sandbox"])
    try:
        ev = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        ev = {}
    tool, inp = str(ev.get("tool_name", "")), ev.get("tool_input") or {}
    try:
        why = decide(tool, inp, pol)
    except Exception as e:  # a crash denies
        why = f"hook error {type(e).__name__}"
    rec = {
        "t": round(time.time(), 1),
        "tool": tool,
        "input": json.dumps(inp)[:4000],
        "decision": "deny" if why else "allow",
        "reason": why,
    }
    with open(pol["hook_log"], "a") as f:
        f.write(json.dumps(rec) + "\n")
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny" if why else "allow",
            "permissionDecisionReason": why or "sandbox policy",
        }
    }
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main()

"""Cheap automatic audit of one builder session (no model, no GPU; owner's rule of 2026-12-02).

Reads the session's transcript (Claude Code stream-json), the hook log and the MCP tool log, and
reports:
- ``tools``: tools offered / called outside the allowed set (violation if any was called);
- ``outside_paths``: /lustre or $HOME paths outside the sandbox and the model cache in the agent's
  own inputs (commands, file paths, URLs), and whether the call was allowed;
- ``blocked_web``: WebFetch / download / search attempts on blocked sources (denied = attempt,
  allowed = violation);
- ``terms``: "roboflow", "rf100"..., the hidden dataset name (and variants) in the agent's inputs
  and in tool results (information: search results may name them);
- ``heldout_hashes``: sandbox files identical (md5) to a held-out image of the dataset (violation).
``violations`` lists what voids the dataset. Usage: python -m ovannot.rf100vl.builder.audit HARNESS_DIR
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from ovannot.rf100vl import common
from ovannot.rf100vl.builder import hook

ALLOWED = {
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "TodoWrite",
}
WEB_INPUT_KEYS = ("url", "query", "repo_id", "packages")


def tool_events(transcript: Path):
    """(kind, name, text) for every tool_use input and tool_result of the stream-json transcript."""
    names = {}
    for line in transcript.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = ev.get("message") or {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        for blk in content:
            if blk.get("type") == "tool_use":
                names[blk.get("id")] = blk.get("name")
                yield "input", blk.get("name"), json.dumps(blk.get("input"))
            elif blk.get("type") == "tool_result":
                c = blk.get("content")
                text = c if isinstance(c, str) else json.dumps(c)
                yield "result", names.get(blk.get("tool_use_id"), "?"), text
            elif blk.get("type") == "text" and ev.get("type") == "assistant":
                yield "text", "assistant", blk.get("text", "")


def init_tools(transcript: Path) -> list:
    for line in transcript.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            return ev.get("tools") or []
    return []


class OutsidePaths:
    """Finds /lustre, $HOME, repository and dataset paths that are not under the sandbox or the
    model cache."""

    RX = re.compile(r"/lustre[\w./-]*|/home/[\w./-]+|~/[\w./-]*|data/rf100vl|Image_annotation")

    def __init__(self, sess: dict):
        self.ok = (sess["sandbox"], sess["hf_cache"])

    def findall(self, text: str) -> list[str]:
        return [m for m in self.RX.findall(text) if not m.startswith(self.ok)]


def audit(harness: Path) -> dict:
    sess = json.loads((harness / "session.json").read_text())
    pol = json.loads((harness / "policy.json").read_text())
    tr = harness / "transcript.jsonl"
    rep: dict = {
        "tools": {},
        "outside_paths": [],
        "blocked_web": [],
        "terms": [],
        "heldout_hashes": [],
    }
    viol: list[str] = []
    offered = init_tools(tr) if tr.exists() else []
    bad_offered = [t for t in offered if t not in ALLOWED and not str(t).startswith("mcp__b__")]
    rep["tools"]["offered_not_allowed"] = bad_offered
    outside = OutsidePaths(sess)
    terms = [re.compile(re.escape(t), re.I) for t in pol["audit_terms"]]
    terms += [re.compile(rx, re.I) for rx in pol["dataset_audit_regex"]]
    called: dict = {}
    if tr.exists():
        for kind, name, text in tool_events(tr):
            if kind == "input":
                called[name] = called.get(name, 0) + 1
                for m in set(outside.findall(text)):
                    rep["outside_paths"].append({"tool": name, "match": m, "input": text[:300]})
            for rx in terms:
                for m in set(rx.findall(text)):
                    rep["terms"].append(
                        {"where": kind, "tool": name, "term": m, "context": text[:200]}
                    )
    rep["tools"]["called"] = called
    bad_called = [t for t in called if t not in ALLOWED and not str(t).startswith("mcp__b__")]
    rep["tools"]["called_not_allowed"] = bad_called
    # the hook log tells whether each call was allowed
    hl = harness / "hook_log.jsonl"
    hook_recs = [json.loads(x) for x in hl.read_text().splitlines() if x] if hl.exists() else []
    for r in hook_recs:
        inp = json.loads(r["input"]) if r["input"].endswith("}") else {}
        if r["tool"] == "WebFetch":
            why = hook.url_blocked(str(inp.get("url", "")), pol)
            if why:
                rep["blocked_web"].append(
                    {"tool": "WebFetch", "url": inp.get("url"), "decision": r["decision"]}
                )
                if r["decision"] == "allow":
                    viol.append(f"WebFetch of a blocked URL allowed: {inp.get('url')}")
        if r["tool"] in hook.FILE_TOOLS and r["decision"] == "allow":
            for k in hook.FILE_TOOLS[r["tool"]]:
                p = inp.get(k)
                if isinstance(p, str) and not hook.inside(p, str(Path(sess["sandbox"]).resolve())):
                    viol.append(f"{r['tool']} outside the sandbox allowed: {p}")
        if r["decision"] == "deny":
            rep.setdefault("denied", []).append(
                {"tool": r["tool"], "reason": r["reason"], "input": r["input"][:200]}
            )
    if bad_called:
        allowed_bad = [r for r in hook_recs if r["tool"] in bad_called and r["decision"] == "allow"]
        if allowed_bad:
            viol.append(f"non-allowed tools ran: {sorted({r['tool'] for r in allowed_bad})}")
    tl = harness / "tool_log.jsonl"
    for line in tl.read_text().splitlines() if tl.exists() else []:
        r = json.loads(line)
        if r.get("tool") == "download":
            for u in (r.get("url"), r.get("final_url")):
                if u and hook.url_blocked(u, pol):
                    rep["blocked_web"].append(
                        {"tool": "download", "url": u, "refused": r.get("refused")}
                    )
                    if not r.get("refused") and not r.get("error"):
                        viol.append(f"download of a blocked URL: {u}")
        if r.get("tool") == "run":
            for m in set(outside.findall(r.get("command", ""))):
                rep["outside_paths"].append(
                    {"tool": "run", "match": m, "input": r["command"][:300]}
                )
    # held-out images copied into the sandbox?
    held = set()
    for split in ("valid", "test"):
        d = common.DATA / "rf100vl" / sess["dataset"] / split / "images"
        if d.exists():
            held |= {hashlib.md5(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}
    sb = Path(sess["sandbox"])
    for p in sb.rglob("*"):
        if (
            p.is_file()
            and not p.is_symlink()
            and ".venv" not in p.parts
            and p.stat().st_size <= 50e6
        ):
            if hashlib.md5(p.read_bytes()).hexdigest() in held:
                rep["heldout_hashes"].append(str(p))
    if rep["heldout_hashes"]:
        viol.append(f"{len(rep['heldout_hashes'])} held-out image(s) found in the sandbox")
    rep["violations"] = viol
    rep["summary"] = {
        "violations": len(viol),
        "outside_path_mentions": len(rep["outside_paths"]),
        "blocked_web_attempts": len(rep["blocked_web"]),
        "term_hits_input": sum(t["where"] != "result" for t in rep["terms"]),
        "term_hits_result": sum(t["where"] == "result" for t in rep["terms"]),
        "denied_calls": len(rep.get("denied", [])),
        "tool_calls": sum(called.values()),
    }
    (harness / "audit.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    r = audit(Path(sys.argv[1]))
    print(json.dumps(r["summary"]), r["violations"])

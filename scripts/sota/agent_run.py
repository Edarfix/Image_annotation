"""Harness of the sandboxed zero-shot detection agent (workstream C, brief of 2026-11-19).

For each image of a list, the harness (login node, x86):
1. makes a session directory OUTSIDE the repository holding only a copy of the image, the class
   names and the SAM 3 server address (``agent_tools.Session``); nothing derived from labels;
2. runs the agent from an empty temporary directory with the stdio MCP server
   ``agent_mcp.py SESSION`` as its only tools:
   - ``claude``: ``claude -p --tools "" --mcp-config CFG --strict-mcp-config --allowedTools
     mcp__det__* --setting-sources "" --no-session-persistence --system-prompt ... --max-turns N
     --input-format stream-json --output-format stream-json --verbose`` (image + text on stdin);
   - ``codex``: ``codex exec --json`` with an isolated CODEX_HOME (auth only, no memories /
     skills / plugins), the same MCP server, shell and web tools disabled by flags; the event
     log is audited: any non-MCP tool item voids the image;
3. audits the transcript (only ``mcp__det__*`` tools offered and called), copies transcript +
   tool log to ``<out>/<tag>/transcripts/``, reads ``submission.json`` and appends a record.
At the end, predictions are written as ``<out>/<tag>/<dataset>/<split>.jsonl`` (propose.py
format, original pixels) for ``evaluate.py``. Images whose run is void (audit) or that never
called submit get no boxes. Resumable: images already in ``records.jsonl`` are skipped.

Usage:
  python scripts/sota/agent_run.py --agent claude --model sonnet --tag c_sonnet_dev \
      --images research/rf100vl_sota/agent_c/lists/dev_pilot.json --split valid --workers 4
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
DATA = Path(os.environ.get("OVANNOT_DATA", ROOT / "data"))
PY = ROOT / ".venv-x86/bin/python"
CLAUDE = os.environ.get(
    "CLAUDE_CODE_EXECPATH",
    str(
        WORK / ".vscode-server/extensions/anthropic.claude-code-2.1.327-linux-x64/resources/"
        "native-binary/claude"
    ),
)
PROMPTS = ROOT / "research/rf100vl_sota/agent_c/prompts"
CODEX_DISABLE = [
    "shell_tool", "unified_exec", "shell_snapshot", "memories", "apps", "plugins",
    "image_generation", "browser_use", "browser_use_external", "in_app_browser", "computer_use",
    "skill_search", "tool_suggest", "sleep_tool", "remote_plugin",
]  # fmt: skip
CODEX_OK_ITEMS = {"agent_message", "reasoning", "mcp_tool_call", "todo_list", "error"}


def coco(dataset: str, split: str) -> dict:
    return json.loads((DATA / "rf100vl" / dataset / split / "_annotations.coco.json").read_text())


def server_address() -> str:
    return (ROOT / "cache/sota/agent/server_C.txt").read_text().split()[0]


def prior_record(prior: Path | None, dataset: str, split: str, image_id: str) -> dict | None:
    """The prediction record of a fusion (e.g. ``five``) for one image (variant C2)."""
    if prior is None:
        return None
    for line in (prior / dataset / f"{split}.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["image_id"] == image_id:
                return r
    return {"boxes": [], "scores": [], "labels": []}


def make_session(
    dataset: str,
    split: str,
    image_id: str,
    server: str,
    max_calls: int,
    prior: Path | None = None,
    prior_k: int = 40,
) -> Path:
    """Session dir with the image copy + class names only (no dataset name, no labels); for C2
    also the top-``prior_k`` boxes of the prior fusion's predictions for this image."""
    c = coco(dataset, split)
    names = [x["name"] for x in sorted(c["categories"], key=lambda x: x["id"])]
    im = next(i for i in c["images"] if f"{split}/{i['id']}" == image_id)
    src = DATA / "rf100vl" / dataset / split / "images" / im["file_name"]
    sdir = Path(tempfile.mkdtemp(prefix="rfvl_C_s_"))
    shutil.copyfile(src, sdir / f"image{src.suffix.lower()}")
    (sdir / "classes.json").write_text(json.dumps(names))
    (sdir / "meta.json").write_text(json.dumps({"server": server, "max_calls": max_calls}))
    pr = prior_record(prior, dataset, split, image_id)
    if pr is not None:
        order = sorted(range(len(pr["scores"])), key=lambda i: -pr["scores"][i])[:prior_k]
        (sdir / "prior.json").write_text(
            json.dumps({k: [pr[k][i] for i in order] for k in ("boxes", "scores", "labels")})
        )
    return sdir


def first_images(sess) -> list[str]:
    """Base64 JPEGs of the initial message: the image, plus the candidate overlay for C2."""
    return [sess.display_image_b64()] + ([sess.prior_overlay_b64()] if sess.prior else [])


def user_text(sess, template: str) -> str:
    return template.format(
        width=sess.dw,
        height=sess.dh,
        n_classes=len(sess.classes),
        classes_json=json.dumps(sess.classes),
        n_prior=len(sess.prior),
        prior_list=sess.prior_text() if sess.prior else "(none)",
    )


# ---- Claude ------------------------------------------------------------------------------
def run_claude(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    from agent_tools import Session

    sess = Session(sdir)
    cfg = {"mcpServers": {"det": {"command": str(PY), "args": [str(Path(__file__).parent / "agent_mcp.py"), str(sdir)]}}}  # fmt: skip
    cwd = Path(tempfile.mkdtemp(prefix="rfvl_C_cwd_"))
    cfg_path = sdir / "mcp.json"
    cfg_path.write_text(json.dumps(cfg))
    msg = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
                for b64 in first_images(sess)
            ]
            + [{"type": "text", "text": user_text(sess, template)}],
        },
    }
    cmd = [
        CLAUDE, "-p", "--model", args.model, "--tools", "", "--system-prompt", system,
        "--mcp-config", str(cfg_path), "--strict-mcp-config", "--allowedTools", "mcp__det__*",
        "--setting-sources", "", "--no-session-persistence", "--max-turns", str(args.max_turns),
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
    ]  # fmt: skip
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            input=json.dumps(msg) + "\n",
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=args.timeout,
        )
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (
            (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
            -9,
        )
    wall = time.time() - t0
    leftover = list(cwd.glob("*"))
    shutil.rmtree(cwd, ignore_errors=True)
    tlog.write_text(out)
    rec = {"rc": rc, "wall_s": round(wall, 1), "tools_offered": None, "tool_calls": [], "bad": []}
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            rec["tools_offered"] = ev.get("tools")
            rec["model_id"] = ev.get("model")
            rec["mcp_status"] = ev.get("mcp_servers")
        elif ev.get("type") == "assistant":
            for blk in ev.get("message", {}).get("content", []):
                if blk.get("type") in ("tool_use", "server_tool_use"):
                    rec["tool_calls"].append(blk.get("name"))
        elif ev.get("type") == "result":
            u = ev.get("usage", {})
            rec["usage"] = {
                k: u.get(k, 0)
                for k in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                    "output_tokens",
                )
            }
            rec["cost_usd"] = ev.get("total_cost_usd")
            rec["num_turns"] = ev.get("num_turns")
            rec["subtype"] = ev.get("subtype")
            rec["final_text"] = (ev.get("result") or "")[:500]
    if "usage" not in rec:  # no result event: CLI error, rate limit, timeout -> not recorded
        rec["infra_error"] = (out[-300:] or "no output") if rc != 0 or not out else "no result"
    offered = rec["tools_offered"] or []
    rec["bad"] = [t for t in offered + rec["tool_calls"] if not str(t).startswith("mcp__det__")]
    rec["audit_ok"] = rec["tools_offered"] is not None and not rec["bad"] and not leftover
    return rec


# ---- Codex -------------------------------------------------------------------------------
def codex_home() -> Path:
    home = WORK / ".tmp/rfvl_C_codex_home"
    home.mkdir(parents=True, exist_ok=True)
    auth = home / "auth.json"
    if not auth.exists():
        auth.symlink_to(Path.home() / ".codex/auth.json")
    (home / "config.toml").write_text("")
    return home


def run_codex(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    from agent_tools import Session

    sess = Session(sdir)
    cwd = Path(tempfile.mkdtemp(prefix="rfvl_C_cwd_"))
    imgdir = Path(tempfile.mkdtemp(prefix="rfvl_C_img_"))
    imgs = []
    for n, b64 in enumerate(first_images(sess)):
        imgs += ["-i", str(imgdir / f"image{n + 1}.jpg")]
        (imgdir / f"image{n + 1}.jpg").write_bytes(base64.b64decode(b64))
    mcp_args = json.dumps([str(Path(__file__).parent / "agent_mcp.py"), str(sdir)])
    cmd = [
        "codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--json",
        "--ephemeral", "-C", str(cwd), *imgs, "-m", args.model,
        "-c", f"model_reasoning_effort={args.effort}", "-c", 'approval_policy="never"',
        "-c", 'web_search="disabled"',
        "-c", f'mcp_servers.det.command="{PY}"', "-c", f"mcp_servers.det.args={mcp_args}",
        "-c", "mcp_servers.det.tool_timeout_sec=300", "-c", 'mcp_servers.det.default_tools_approval_mode="approve"', "-c", "mcp_servers.det.startup_timeout_sec=60",
    ]  # fmt: skip
    for f in CODEX_DISABLE:
        cmd += ["--disable", f]
    cmd.append("-")
    prompt = f"{system}\n\n---\n\n{user_text(sess, template)}"
    env = dict(os.environ, CODEX_HOME=str(codex_home()))
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=args.timeout,
            env=env,
        )
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err, rc = "", -9
    wall = time.time() - t0
    leftover = list(cwd.glob("*"))
    shutil.rmtree(cwd, ignore_errors=True)
    shutil.rmtree(imgdir, ignore_errors=True)
    tlog.write_text(out + ("\n#STDERR\n" + err[-4000:] if err else ""))
    rec = {"rc": rc, "wall_s": round(wall, 1), "tool_calls": [], "bad": [], "item_types": {}}
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type", "").startswith("item."):
            it = ev.get("item", {})
            ty = it.get("type") or it.get("item_type")
            if ev["type"] == "item.started" or ev["type"] == "item.completed":
                rec["item_types"][ty] = rec["item_types"].get(ty, 0) + (
                    ev["type"] == "item.completed"
                )
            if ty == "mcp_tool_call" and ev["type"] == "item.completed":
                rec["tool_calls"].append(f"{it.get('server')}.{it.get('tool')}")
                if it.get("server") != "det":
                    rec["bad"].append(f"{it.get('server')}.{it.get('tool')}")
            elif ty not in CODEX_OK_ITEMS:
                rec["bad"].append(ty)
        elif ev.get("type") in ("turn.failed", "error"):
            rec["infra_error"] = str(ev.get("message") or ev.get("error"))[:300]
        elif ev.get("type") == "turn.completed":
            for k in usage:
                usage[k] += ev.get("usage", {}).get(k, 0)
    rec["usage"] = usage
    rec["bad"] = sorted(set(map(str, rec["bad"])))
    rec["audit_ok"] = not rec["bad"] and not leftover and rc == 0
    return rec


# ---- driver ------------------------------------------------------------------------------
def write_predictions(base: Path, split: str) -> None:
    recs = [json.loads(x) for x in (base / "records.jsonl").read_text().splitlines() if x.strip()]
    by_ds: dict[str, list] = {}
    for r in recs:
        by_ds.setdefault(r["dataset"], []).append(r)
    for ds, rs in by_ds.items():
        d = base / ds
        d.mkdir(parents=True, exist_ok=True)
        lines = []
        for r in rs:
            sub = r.get("submission") if r.get("audit_ok") else None
            sub = sub or {"boxes": [], "scores": [], "labels": []}
            lines.append(json.dumps({"image_id": r["image_id"], **sub}))
        (d / f"{split}.jsonl").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["claude", "codex"], default="claude")
    p.add_argument("--model", default="sonnet")
    p.add_argument("--effort", default="medium", help="codex reasoning effort")
    p.add_argument("--tag", required=True)
    p.add_argument("--images", required=True, type=Path, help="JSON {dataset: [image_id]}")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0, help="first N images overall (0 = all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-calls", type=int, default=12)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--system", default=str(PROMPTS / "system_v1.md"))
    p.add_argument("--user", default=str(PROMPTS / "user_v1.txt"))
    p.add_argument("--out", type=Path, default=ROOT / "cache/sota/agent_c")
    p.add_argument("--usage-log", default="", help="task name: append a subscription_usage line")
    p.add_argument("--prior", type=Path, default=None, help="C2: fusion predictions dir (five)")
    p.add_argument("--prior-k", type=int, default=40)
    args = p.parse_args()

    system, template = Path(args.system).read_text(), Path(args.user).read_text()
    server = server_address()
    base = args.out / args.tag
    (base / "transcripts").mkdir(parents=True, exist_ok=True)
    (base / "run_args.json").write_text(json.dumps(vars(args), default=str, indent=1))
    rec_path = base / "records.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(x)["image_id_full"] for x in rec_path.read_text().splitlines() if x}
    todo = [
        (ds, iid)
        for ds, ids in json.loads(args.images.read_text()).items()
        for iid in ids
        if f"{ds}/{iid}" not in done
    ]
    if args.limit:
        todo = todo[: args.limit]
    lock = threading.Lock()
    runner = run_claude if args.agent == "claude" else run_codex
    new: list[dict] = []

    def one(item):
        ds, iid = item
        name = f"{ds}__{iid.replace('/', '_')}"
        sdir = make_session(ds, args.split, iid, server, args.max_calls, args.prior, args.prior_k)
        try:
            rec = runner(sdir, args, system, template, base / "transcripts" / f"{name}.jsonl")
            sub = sdir / "submission.json"
            rec["submitted"] = sub.exists()
            rec["submission"] = json.loads(sub.read_text()) if sub.exists() else None
            tl = sdir / "tool_log.jsonl"
            if tl.exists():
                shutil.copyfile(tl, base / "transcripts" / f"{name}.tools.jsonl")
                rec["n_tool_calls_server"] = len(tl.read_text().splitlines())
        finally:
            shutil.rmtree(sdir, ignore_errors=True)
        rec.update(dataset=ds, image_id=iid, image_id_full=f"{ds}/{iid}")
        if rec.get("infra_error") and not rec.get("submitted"):
            print(f"infra error, not recorded (rerun resumes): {ds} {iid}: {rec['infra_error'][:200]}", flush=True)
            return
        with lock:
            with rec_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            new.append(rec)
            u = rec.get("usage", {})
            tot = sum(
                v for k, v in u.items() if k != "output_tokens" and k != "cached_input_tokens"
            )
            print(
                f"[{len(new)}/{len(todo)}] {ds} {iid}: audit={rec['audit_ok']} "
                f"submitted={rec['submitted']} n={len((rec['submission'] or {}).get('boxes', []))} "
                f"calls={len(rec['tool_calls'])} in={tot} out={u.get('output_tokens')} "
                f"${rec.get('cost_usd')} {rec['wall_s']}s",
                flush=True,
            )

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    write_predictions(base, args.split)
    if args.usage_log and new:
        tin = sum(
            sum(
                v
                for k, v in r.get("usage", {}).items()
                if k not in ("output_tokens", "cached_input_tokens")
            )
            for r in new
        )
        tout = sum(r.get("usage", {}).get("output_tokens", 0) for r in new)
        usd = [r.get("cost_usd") for r in new if r.get("cost_usd") is not None]
        line = {
            "date": time.strftime("%Y-%m-%d"),
            "who": "C",
            "task": f"{args.usage_log} ({len(new)} images, tag {args.tag})",
            "model": new[0].get("model_id") or args.model,
            "input_tokens": tin,
            "output_tokens": tout,
            "usd_equiv": round(sum(usd), 4) if usd else None,
        }
        with (ROOT / "research/rf100vl_sota/subscription_usage.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        print("usage:", line)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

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
  python -m ovannot.rf100vl.agent.run --agent claude --model sonnet --tag c_sonnet_dev \
      --images configs/rf100vl/agent/lists/dev_pilot.json --split valid --workers 4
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

from ovannot.rf100vl import common

ROOT = common.ROOT
WORK = common.WORKING_DIR
DATA = common.DATA
PY = ROOT / ".venv-x86/bin/python"
CLAUDE = common.claude_binary()
# Child CLIs keep the owner's privacy settings (no telemetry, no error or feedback upload);
# `--setting-sources ""` (Claude) and the isolated CODEX_HOME would otherwise drop them.
PRIVACY_ENV = {
    "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_BUG_COMMAND": "1",
    "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY": "1", "DO_NOT_TRACK": "1",
}  # fmt: skip
CODEX_PRIVACY = '[analytics]\nenabled = false\n[feedback]\nenabled = false\n[otel]\nexporter = "none"\nmetrics_exporter = "none"\ntrace_exporter = "none"\nlog_user_prompt = false\n'
PROMPTS = ROOT / "configs/rf100vl/agent/prompts"
CODEX_DISABLE = [
    "shell_tool", "unified_exec", "shell_snapshot", "memories", "apps", "plugins",
    "image_generation", "browser_use", "browser_use_external", "in_app_browser", "computer_use",
    "skill_search", "tool_suggest", "sleep_tool", "remote_plugin",
]  # fmt: skip
CODEX_OK_ITEMS = {"agent_message", "reasoning", "mcp_tool_call", "todo_list", "error"}


def server_address(path: str | Path = ROOT / "cache/rf100vl/agent/server_C.txt") -> str:
    return Path(path).read_text().split()[0]


def pick_example(dataset: str) -> tuple[dict, list[dict]]:
    """1-shot example: the image of the dataset's 10-shot ``train`` split showing the most
    classes (ties: fewest boxes, then the first id). Uses train labels only (few_shot setting)."""
    c = common.coco(dataset, "train")
    anns: dict[int, list[dict]] = {}
    for a in c["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    cands = [im for im in c["images"] if anns.get(im["id"])]
    im = min(
        cands,
        key=lambda i: (
            -len({a["category_id"] for a in anns[i["id"]]}),
            len(anns[i["id"]]),
            i["id"],
        ),
    )
    return im, anns[im["id"]]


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
    shots: int = 0,
    view: dict | None = None,
) -> Path:
    """Session dir with the image copy + class names only (no dataset name, no labels); for C2
    also the top-``prior_k`` boxes of the prior fusion's predictions for this image."""
    c = common.coco(dataset, split)
    names = [x["name"] for x in sorted(c["categories"], key=lambda x: x["id"])]
    im = next(i for i in c["images"] if f"{split}/{i['id']}" == image_id)
    src = DATA / "rf100vl" / dataset / split / "images" / im["file_name"]
    sdir = Path(tempfile.mkdtemp(prefix="rfvl_C_s_"))
    shutil.copyfile(src, sdir / f"image{src.suffix.lower()}")
    (sdir / "classes.json").write_text(json.dumps(names))
    # ``view`` (agent v4): coords, max_side, max_mp, ruler, example_crops, max_turns (tools.Session)
    meta = {"server": server, "max_calls": max_calls, **(view or {})}
    (sdir / "meta.json").write_text(json.dumps(meta))
    if shots:
        cats = sorted(c["categories"], key=lambda x: x["id"])
        cid = {x["id"]: k for k, x in enumerate(cats)}
        ex, ex_anns = pick_example(dataset)
        exsrc = DATA / "rf100vl" / dataset / "train" / "images" / ex["file_name"]
        shutil.copyfile(exsrc, sdir / f"example{exsrc.suffix.lower()}")
        (sdir / "example.json").write_text(json.dumps({
            "boxes": [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in ex_anns],
            "labels": [cid[a["category_id"]] for a in ex_anns],
        }))  # fmt: skip
    pr = prior_record(prior, dataset, split, image_id)
    if pr is not None:
        order = sorted(range(len(pr["scores"])), key=lambda i: -pr["scores"][i])[:prior_k]
        (sdir / "prior.json").write_text(
            json.dumps({k: [pr[k][i] for i in order] for k in ("boxes", "scores", "labels")})
        )
    return sdir


def first_images(sess) -> list[str]:
    """Base64 JPEGs of the initial message: the 1-shot example (if any), the image, and the
    candidate overlay for C2."""
    return (
        ([sess.example_b64()] if sess.example else [])
        + ([sess.example_crops_b64()] if sess.example and sess.example_crops else [])
        + [sess.display_image_b64()]
        + ([sess.prior_overlay_b64()] if sess.prior else [])
    )


def user_text(sess, template: str) -> str:
    return (
        template.format(
            width=sess.dw,
            height=sess.dh,
            n_classes=len(sess.classes),
            classes_json=json.dumps(sess.classes),
            n_prior=len(sess.prior),
            prior_list=sess.prior_text() if sess.prior else "(none)",
            example=sess.example_text() if sess.example else "",
            size_text=sess.size_text(),
            coords_text=sess.coords_text(),
            max_calls=sess.max_calls,
            max_turns=sess.max_turns,
        ).strip()
        + "\n"
    )


# ---- Claude ------------------------------------------------------------------------------
def run_claude(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    from ovannot.rf100vl.agent.tools import Session

    sess = Session(sdir)
    cfg = {"mcpServers": {"det": {"command": str(PY), "args": [str(Path(__file__).parent / "mcp.py"), str(sdir)]}}}  # fmt: skip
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
    if args.claude_effort:
        cmd += ["--effort", args.claude_effort]
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            env=dict(os.environ, **PRIVACY_ENV),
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
    (home / "config.toml").write_text(CODEX_PRIVACY)
    return home


def run_codex(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    from ovannot.rf100vl.agent.tools import Session

    sess = Session(sdir)
    cwd = Path(tempfile.mkdtemp(prefix="rfvl_C_cwd_"))
    imgdir = Path(tempfile.mkdtemp(prefix="rfvl_C_img_"))
    imgs = []
    for n, b64 in enumerate(first_images(sess)):
        imgs += ["-i", str(imgdir / f"image{n + 1}.jpg")]
        (imgdir / f"image{n + 1}.jpg").write_bytes(base64.b64decode(b64))
    mcp_args = json.dumps([str(Path(__file__).parent / "mcp.py"), str(sdir)])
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
    env = dict(os.environ, CODEX_HOME=str(codex_home()), **PRIVACY_ENV)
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
    p.add_argument(
        "--agent",
        choices=["claude", "codex", "openai"],
        default="claude",
        help="openai: OpenAI-compatible chat API with tools (vLLM, Mistral API)",
    )
    p.add_argument(
        "--shots",
        type=int,
        choices=[0, 1],
        default=0,
        help="1: show one annotated train image of the dataset (few_shot setting)",
    )
    p.add_argument("--server", default=None, help="SAM 3 server host:port (default: server_C.txt)")
    p.add_argument("--server-file", default=None, help="file holding the SAM 3 server host:port")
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
    p.add_argument("--out", type=Path, default=ROOT / "cache/rf100vl/agent_c")
    p.add_argument("--usage-log", default="", help="task name: append a subscription_usage line")
    p.add_argument("--prior", type=Path, default=None, help="C2: fusion predictions dir (five)")
    p.add_argument("--prior-k", type=int, default=40)
    g = p.add_argument_group("agent v4 harness (defaults = v1-v3 behaviour)")
    g.add_argument("--coords", choices=["pixel", "rel1000"], default="pixel", help="agent frame")
    g.add_argument("--max-side", type=int, default=0, help="image long side shown (0: 1568)")
    g.add_argument("--max-mp", type=float, default=0.0, help="and at most this many megapixels")
    g.add_argument(
        "--ruler", action="store_true", help="coordinate margins on zoom / show_boxes, clip notes"
    )
    g.add_argument("--example-crops", action="store_true", help="1-shot: + enlarged box crops")
    g.add_argument("--claude-effort", default="", help="claude --effort (default: not passed)")
    from ovannot.rf100vl.agent import openloop

    openloop.add_args(p)
    args = p.parse_args()

    system, template = Path(args.system).read_text(), Path(args.user).read_text()
    server = args.server or (
        server_address(args.server_file) if args.server_file else server_address()
    )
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
    view = {"coords": args.coords, "ruler": args.ruler, "example_crops": args.example_crops}
    view["max_turns"] = args.max_turns
    if args.max_side:
        view["max_side"] = args.max_side
    if args.max_mp:
        view["max_mp"] = args.max_mp
    lock = threading.Lock()
    runner = {"claude": run_claude, "codex": run_codex, "openai": openloop.run_openai}[args.agent]
    spent = [0.0]
    billed: list[dict] = []  # every API run, recorded or not (failed runs cost tokens too)
    new: list[dict] = []

    def one(item):
        ds, iid = item
        name = f"{ds}__{iid.replace('/', '_')}"
        if args.usd_cap and spent[0] >= args.usd_cap:
            print(f"usd cap {args.usd_cap} reached, skipped: {ds} {iid}", flush=True)
            return
        sdir = make_session(
            ds, args.split, iid, server, args.max_calls, args.prior, args.prior_k, args.shots, view
        )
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
        if rec.get("api_usd") is not None:
            with lock:
                billed.append(rec)
                spent[0] += rec["api_usd"]
        if rec.get("infra_error") and not rec.get("submitted"):
            print(
                f"infra error, not recorded (rerun resumes): {ds} {iid}: {rec['infra_error'][:200]}",
                flush=True,
            )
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
    if args.agent == "openai":
        openloop.log_api_usage(args, billed)
    elif args.usage_log and new:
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
            "who": os.environ.get("RFVL_WHO", "C"),
            "task": f"{args.usage_log} ({len(new)} images, tag {args.tag})",
            "model": new[0].get("model_id") or args.model,
            "input_tokens": tin,
            "output_tokens": tout,
            "usd_equiv": round(sum(usd), 4) if usd else None,
        }
        with (ROOT / "results/usage/subscription_usage.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        print("usage:", line)


if __name__ == "__main__":
    main()

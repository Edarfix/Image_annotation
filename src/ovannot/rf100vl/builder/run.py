"""Harness of p40_builder: Claude Code builds a 10-shot detection pipeline for one dataset, then the
harness runs that pipeline on the held-out images and stores the predictions for the frozen
evaluation. Design, anti-cheating and residual risks: logs/question.txt Q-A2-1; settings:
configs/rf100vl/builder/builder.yaml.

Per dataset (login node, resumable from ``<out>/<tag>/<dataset>/harness/state.json``):
1. ``sandbox``: anonymous copy of the 10-shot train split + starter kit (``sandbox.py``), the session
   policy (hook / MCP / audit) and the Claude settings (hook only), all outside the sandbox;
2. ``hold``: a 1-GPU holder job ``rfvl_a2_<sid>`` (``scripts/slurm/builder_hold.sbatch``) whose
   ``--time`` = session cap + prediction cap; the session clock starts when it runs; a venv with the
   container's packages is created in the sandbox;
3. ``session``: ``claude -p`` (tools: Read Write Edit Glob Grep WebFetch WebSearch TodoWrite + MCP
   ``b``; PreToolUse hook; no Bash), killed at the token / turn / wall / GPU caps (usage summed live
   from the stream-json transcript and written to usage.json for the agent's budget line);
4. ``audit`` (``audit.py``);
5. ``predict``: ``pipeline/predict.sh`` on the anonymised held-out images (container, no network,
   sandbox read-only), as a step of the same holder job, then the job is cancelled;
6. ``store``: lines mapped back to image ids and checked (labels in range, finite boxes clipped to
   the image, <= 500 per image) -> ``<out>/<tag>/<dataset>/<split>.jsonl``; a session record is
   appended to ``<out>/<tag>/records.jsonl`` and a usage line to results/usage/subscription_usage.jsonl.
A voided audit (violation) or a failed prediction stores a file without boxes: the dataset scores 0
(never skipped).

Usage: python -m ovannot.rf100vl.builder.run --datasets dev --split valid --tag pilot_v1 [--parallel 5]
Evaluate: python -m ovannot.rf100vl.evaluate --pred builder/pilot_v1 --split valid --group dev --name p40_pilot_v1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ovannot.rf100vl import common
from ovannot.rf100vl.builder import audit as audit_mod
from ovannot.rf100vl.builder import sandbox
from ovannot.rf100vl.builder.container import container_cmd

ROOT = common.ROOT
PY = ROOT / ".venv-x86/bin/python"
HOOK = Path(__file__).with_name("hook.py")
PRIVACY_ENV = {
    "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_BUG_COMMAND": "1",
    "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY": "1", "DO_NOT_TRACK": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
}  # fmt: skip
BUILTIN = "Read,Write,Edit,Glob,Grep,WebFetch,WebSearch,TodoWrite"
MCP_TOOLS = ["run", "pip_install", "hf_download", "download", "budget"]
LOCK = threading.Lock()


def log(ds: str, msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} [{ds}] {msg}", flush=True)


def dataset_regexes(dataset: str) -> tuple[list[str], list[str]]:
    """(blocking regexes, audit regexes) for the hidden dataset name: '-', '_' and ' ' interchangeable.
    Short single words (e.g. 'train', 'actions') are neither blocked nor audited (false hits)."""
    toks = [t for t in re.split(r"[-_ ]+", dataset) if t]
    rx = r"[-_ ]?".join(re.escape(t) for t in toks)
    block = [rx] if len(toks) >= 2 or len(dataset) >= 10 else []
    audit = [rf"\b{rx}\b"] if len(toks) >= 2 or len(dataset) >= 8 else []  # not 'train', 'actions'
    return block, audit


def write_policy(harness: Path, sess: dict, cfg: dict) -> dict:
    pol = dict(cfg["policy"])
    block, aud = dataset_regexes(sess["dataset"])
    pol["dataset_regex"] = block
    pol["dataset_audit_regex"] = aud
    pol["blocked_url_regex"] = pol["blocked_url_regex"] + block
    pol["blocked_query_regex"] = pol["blocked_query_regex"] + block
    pol["sandbox"] = sess["sandbox"]
    pol["hook_log"] = str(harness / "hook_log.jsonl")
    (harness / "policy.json").write_text(json.dumps(pol, indent=1))
    hooks = {"PreToolUse": [{"matcher": "*", "hooks": [
        {"type": "command", "command": f"/usr/bin/python3 -I {HOOK} {harness / 'policy.json'}", "timeout": 30}]}]}  # fmt: skip
    deny = ["Bash", "Task", "Agent", "NotebookEdit", "Skill"]
    deny += [f"WebFetch(domain:{h})" for h in cfg["policy"]["blocked_hosts"]]
    deny += [f"WebFetch(domain:*.{h})" for h in cfg["policy"]["blocked_hosts"]]
    settings = {"hooks": hooks, "permissions": {"deny": deny, "defaultMode": "dontAsk"},
                "disableAllHooks": False}  # fmt: skip
    (harness / "claude_settings.json").write_text(json.dumps(settings, indent=1))
    mcp = {"mcpServers": {"b": {"command": str(PY), "args": ["-m", "ovannot.rf100vl.builder.mcp_server", str(harness)],
                                "env": {"PYTHONPATH": str(ROOT / "src")}}}}  # fmt: skip
    (harness / "mcp.json").write_text(json.dumps(mcp))
    return pol


def save(harness: Path, name: str, obj: dict) -> None:
    tmp = harness / f".{name}.tmp"
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(harness / name)


def squeue_state(jobid: str) -> str:
    p = subprocess.run(["squeue", "-h", "-j", jobid, "-o", "%T"], capture_output=True, text=True)
    return p.stdout.strip()


HOLDERS: set[str] = set()  # holder jobs submitted by this driver and not yet cancelled
CHILDREN: set[int] = set()  # process groups of the running Claude sessions


def cancel_holder(jobid: str) -> None:
    subprocess.run(["scancel", jobid], capture_output=True)
    with LOCK:
        HOLDERS.discard(jobid)


def cancel_all(*_sig) -> None:
    """On any exit of the driver (atexit, SIGTERM/SIGINT/SIGHUP): no holder is left behind."""
    for pg in list(CHILDREN):
        try:
            os.killpg(pg, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for j in list(HOLDERS):
        cancel_holder(j)
    if _sig:
        os._exit(1)


def heartbeat(harness: Path, stop: threading.Event) -> None:
    """Touched every minute while this driver works on the dataset; the holder job ends itself
    when it is older than 10 minutes (scripts/slurm/builder_hold.sbatch)."""
    hb = harness / "heartbeat"
    while not stop.is_set():
        hb.touch()
        stop.wait(60)


def submit_holder(sess: dict, caps: dict, harness: Path) -> str:
    total_min = math.ceil(caps["session_gpu_hours"] * 60 + caps["predict_minutes"] + 15)
    (harness / "heartbeat").touch()
    cmd = [
        "sbatch", "--parsable", "-J", f"rfvl_a2_{sess['sid']}", f"--time={total_min}",
        f"-c{caps['cpus']}", "--gres=gpu:1",  # memory follows the cores on this cluster (no --mem)
        str(ROOT / "scripts/slurm/builder_hold.sbatch"), str(harness / "heartbeat"), "10",
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    jobid = out.strip().split(";")[0]
    with LOCK:
        HOLDERS.add(jobid)
    return jobid


def step(sess: dict, inner: str, minutes: int, mode: str, logf: Path, eval_dir: str = "") -> int:
    with logf.open("a") as f:
        p = subprocess.Popen(container_cmd(sess, inner, minutes, mode, eval_dir), stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
        try:
            return p.wait(timeout=minutes * 60 + 120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(20)
            os.killpg(p.pid, signal.SIGKILL)
            return -9


# ---- the Claude session ---------------------------------------------------------------------
def claude_env() -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "AI_AGENT"))
    }
    env.update(PRIVACY_ENV)
    return env


def run_session(harness: Path, sess: dict, cfg: dict, args) -> dict:
    caps = sess["caps"]
    system = (sandbox.CONF / "system.md").read_text()
    prompt = (Path(sess["sandbox"]) / "TASK.md").read_text()
    cmd = [
        common.claude_binary(), "-p", "--model", args.model, "--effort", args.effort,
        "--tools", BUILTIN, "--allowedTools", ",".join([BUILTIN] + [f"mcp__b__{t}" for t in MCP_TOOLS]),
        "--permission-mode", "dontAsk", "--settings", str(harness / "claude_settings.json"),
        "--setting-sources", "", "--mcp-config", str(harness / "mcp.json"), "--strict-mcp-config",
        "--no-session-persistence", "--disable-slash-commands", "--system-prompt", system,
        "--max-turns", str(caps["max_turns"]), "--output-format", "stream-json", "--verbose",
    ]  # fmt: skip
    env = claude_env()
    env["MCP_TOOL_TIMEOUT"] = str((caps["run_timeout_max_min"] + 10) * 60 * 1000)
    env["MCP_TIMEOUT"] = "120000"
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "32000"
    usage = {"input": 0, "cache_creation": 0, "cache_read": 0, "output": 0, "total": 0, "turns": 0}
    per_msg: dict = {}
    stop = {"reason": None}
    t0 = time.time()
    deadline_wall = t0 + caps["wall_hours"] * 3600
    tr = (harness / "transcript.jsonl").open("a")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(harness / "claude_stderr.log").open("a"),
                         text=True, cwd=sess["sandbox"], env=env, start_new_session=True)  # fmt: skip
    CHILDREN.add(p.pid)
    p.stdin.write(prompt)
    p.stdin.close()

    def kill(reason: str) -> None:
        if stop["reason"] is None:
            stop["reason"] = reason
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def watchdog() -> None:
        while p.poll() is None:
            now = time.time()
            if now > deadline_wall:
                kill("wall cap")
            elif now > sess["deadline"] + 120:
                kill("GPU session cap")
            time.sleep(10)

    threading.Thread(target=watchdog, daemon=True).start()
    result = None
    for line in p.stdout:
        tr.write(line)
        tr.flush()
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            msg = ev.get("message", {})
            u = msg.get("usage") or {}
            mid = msg.get("id")
            prev = per_msg.get(mid, {})
            per_msg[mid] = {k: max(prev.get(k, 0), u.get(k, 0) or 0) for k in
                            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}  # fmt: skip
            usage["input"] = sum(m["input_tokens"] for m in per_msg.values())
            usage["cache_creation"] = sum(
                m["cache_creation_input_tokens"] for m in per_msg.values()
            )
            usage["cache_read"] = sum(m["cache_read_input_tokens"] for m in per_msg.values())
            usage["output"] = sum(m["output_tokens"] for m in per_msg.values())
            usage["total"] = (
                usage["input"] + usage["cache_creation"] + usage["cache_read"] + usage["output"]
            )
            usage["turns"] = len(per_msg)
            save(harness, "usage.json", usage)
            if usage["total"] >= caps["max_tokens"]:
                kill("token cap")
        elif ev.get("type") == "result":
            result = ev
    p.wait()
    CHILDREN.discard(p.pid)
    tr.close()
    rec = {
        "rc": p.returncode,
        "wall_s": round(time.time() - t0, 1),
        "stop": stop["reason"],
        "usage_live": usage,
    }
    if result:
        u = result.get("usage") or {}
        rec["usage"] = {k: u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                  "cache_read_input_tokens", "output_tokens")}  # fmt: skip
        rec["model_usage"] = result.get("modelUsage")
        rec["cost_usd_equiv"] = result.get("total_cost_usd")
        rec["num_turns"] = result.get("num_turns")
        rec["subtype"] = result.get("subtype")
        rec["final_text"] = (result.get("result") or "")[:3000]
        rec["is_error"] = bool(result.get("is_error"))
        rec["api_error"] = result.get("api_error") or result.get("api_error_type")
    # No usable session (usage limit, API error, CLI failure): FAILED, to retry later; never scored.
    rec["failed"] = (result is None or rec.get("is_error", False) or usage["total"] == 0) and stop[
        "reason"
    ] is None
    return rec


# ---- predictions -----------------------------------------------------------------------------
def store_predictions(harness: Path, eval_dir: Path, split: str, dest: Path) -> dict:
    mapping = json.loads((harness / f"eval_map_{split}.json").read_text())
    sizes = {}
    from PIL import Image

    for f in mapping:
        with Image.open(eval_dir / "images" / f) as im:
            sizes[f] = im.size
    out_f = eval_dir / "out" / "preds.jsonl"
    got: dict = {}
    bad = 0
    n_cls = json.loads((harness / "session.json").read_text())["n_classes"]
    if out_f.exists():
        for line in out_f.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
                f = os.path.basename(str(r["file"]))
                if f not in mapping:
                    bad += 1
                    continue
                w, h = sizes[f]
                rows = []
                for b, s, lab in zip(r["boxes"], r["scores"], r["labels"], strict=True):
                    x0, y0, x1, y1 = (float(v) for v in b)
                    s, lab = float(s), int(lab)
                    if not all(map(math.isfinite, (x0, y0, x1, y1, s))) or not 0 <= lab < n_cls:
                        bad += 1
                        continue
                    x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
                    y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
                    if x1 - x0 <= 0 or y1 - y0 <= 0:
                        continue
                    rows.append((s, [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], lab))
                rows.sort(key=lambda t: -t[0])
                got[f] = rows[:500]
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                bad += 1
    recs = []
    for f, iid in mapping.items():
        rows = got.get(f, [])
        recs.append({"image_id": iid, "boxes": [r[1] for r in rows], "scores": [round(r[0], 5) for r in rows],
                     "labels": [r[2] for r in rows]})  # fmt: skip
    common.write_predictions(dest, recs)
    return {"n_images": len(mapping), "n_predicted": len(got), "bad_items": bad,
            "n_boxes": sum(len(v) for v in got.values())}  # fmt: skip


def gpu_hours(jobid: str) -> float | None:
    p = subprocess.run(["sacct", "-j", jobid, "-X", "-n", "-P", "--format=ElapsedRaw,State"],
                       capture_output=True, text=True)  # fmt: skip
    try:
        return round(int(p.stdout.split("|")[0]) / 3600, 3)
    except (ValueError, IndexError):
        return None


def snapshot_pipeline(sb: Path, harness: Path) -> None:
    """Keep what the agent built for the report: pipeline/README.md, the text files of pipeline/
    (code, <= 200 kB each) and the list of every sandbox file with its size."""
    keep = harness / "pipeline"
    keep.mkdir(exist_ok=True)
    files = []
    for f in sorted(sb.rglob("*")):
        if (
            f.is_file()
            and not f.is_symlink()
            and not {".venv", ".home", ".tmp", ".pip_tmp"} & set(f.relative_to(sb).parts)
        ):
            rel = f.relative_to(sb)
            files.append({"path": str(rel), "bytes": f.stat().st_size})
            if (
                rel.parts[0] == "pipeline"
                and f.suffix in (".py", ".sh", ".md", ".json", ".yaml", ".txt")
                and f.stat().st_size <= 200_000
            ):
                dest = keep / rel.relative_to("pipeline")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dest)
    (harness / "sandbox_files.json").write_text(json.dumps(files, indent=0))


# ---- one dataset -----------------------------------------------------------------------------
def ensure_holder(ds: str, sess: dict, caps: dict, harness: Path) -> None:
    """Wait until the session's holder job runs; (re)submit it if it is missing or ended."""
    while True:
        state = squeue_state(sess["jobid"]) if sess.get("jobid") else ""
        if state not in ("PENDING", "CONFIGURING", "RUNNING"):
            sess["jobid"] = submit_holder(sess, caps, harness)
            save(harness, "session.json", sess)
            log(ds, f"holder job {sess['jobid']} submitted")
            continue
        with LOCK:
            HOLDERS.add(sess["jobid"])
        if state == "RUNNING":
            return
        time.sleep(30)


def run_dataset(ds: str, args, cfg: dict) -> dict | None:
    """One dataset, with a heartbeat for its holder job; the holder is cancelled on any exit."""
    stop = threading.Event()
    hb = threading.Thread(
        target=heartbeat, args=(args.out / args.tag / ds / "harness", stop), daemon=True
    )
    (args.out / args.tag / ds / "harness").mkdir(parents=True, exist_ok=True)
    hb.start()
    try:
        return _run_dataset(ds, args, cfg)
    finally:
        stop.set()
        f = args.out / args.tag / ds / "harness" / "session.json"
        if f.exists() and json.loads(f.read_text()).get("jobid"):
            cancel_holder(json.loads(f.read_text())["jobid"])


def _run_dataset(ds: str, args, cfg: dict) -> dict | None:
    base = args.out / args.tag
    harness = base / ds / "harness"
    st_f = harness / "state.json"
    st = json.loads(st_f.read_text()) if st_f.exists() else {"stage": "new"}
    caps = dict(cfg["caps"], **{k: v for k, v in args.caps.items() if v is not None})
    if st["stage"] == "new":
        caps_text = dict(caps, max_tokens_m=f"{caps['max_tokens'] / 1e6:.1f}")
        sess = sandbox.make_sandbox(ds, harness, cfg, caps_text)
        sess.update(caps=caps, sif=cfg["container"]["sif"], hf_cache=str(sandbox.wd_path(cfg["container"]["hf_cache"])),
                    split=args.split, tag=args.tag, model=args.model)  # fmt: skip
        save(harness, "session.json", sess)
        write_policy(harness, sess, cfg)
        st = {"stage": "sandbox"}
        save(harness, "state.json", st)
        log(
            ds,
            f"sandbox {sess['sandbox']} ({sess['n_train_images']} images, {sess['n_train_boxes']} boxes)",
        )
    sess = json.loads((harness / "session.json").read_text())
    if args.stop_after == "sandbox":
        return None
    if st["stage"] == "sandbox":
        ensure_holder(ds, sess, caps, harness)
        log(ds, "holder running; creating the venv")
        venv = f"{sess['sandbox']}/.venv"
        setup = (
            f"python3 -m venv --system-site-packages {venv} && {venv}/bin/python -I -m pip install "
            "--no-input --disable-pip-version-check pycocotools==2.0.11"
        )
        rc = step(sess, setup, 15, "pip", harness / "setup.log")
        if rc != 0:
            raise RuntimeError(f"venv creation failed (rc {rc}), see {harness / 'setup.log'}")
        sess["t_start"] = time.time()
        sess["deadline"] = sess["t_start"] + caps["session_gpu_hours"] * 3600
        save(harness, "session.json", sess)
        st = {"stage": "hold"}
        save(harness, "state.json", st)
    if st["stage"] == "failed":
        if not args.retry_failed:
            log(ds, "FAILED earlier (no usable session): skipped; use --retry-failed")
            return None
        n = len(list(harness.glob("transcript_failed_*.jsonl")))
        for f in ("transcript", "session_result", "usage", "hook_log", "tool_log"):
            src = (
                harness / f"{f}.json"
                if f in ("session_result", "usage")
                else harness / f"{f}.jsonl"
            )
            if src.exists():
                src.rename(harness / f"{f}_failed_{n}{src.suffix}")
        sess.pop("jobid", None)
        save(harness, "session.json", sess)
        st = {"stage": "sandbox"}
        save(harness, "state.json", st)
    if st["stage"] == "hold" and (harness / "transcript.jsonl").exists():
        log(ds, "the session was interrupted (driver died): kept as is, never rerun")
        if not (harness / "session_result.json").exists():
            u = (
                json.loads((harness / "usage.json").read_text())
                if (harness / "usage.json").exists()
                else {}
            )
            save(
                harness,
                "session_result.json",
                {"rc": None, "wall_s": None, "stop": "driver died", "usage_live": u},
            )
        st = {"stage": "session_done"}
        save(harness, "state.json", st)
    if st["stage"] == "hold":
        log(ds, f"session starts ({args.model}); caps {caps['max_tokens'] / 1e6:.1f}M tokens, "
            f"{caps['max_turns']} turns, {caps['session_gpu_hours']} GPU-h")  # fmt: skip
        rec = run_session(harness, sess, cfg, args)
        save(harness, "session_result.json", rec)
        log(ds, f"session ended: stop={rec['stop']} turns={rec.get('num_turns')} tokens={rec['usage_live']['total']} "
            f"wall={rec['wall_s']}s")  # fmt: skip
        st = {"stage": "session_done"}
        if rec["failed"]:
            st = {"stage": "failed", "why": rec.get("api_error") or rec.get("final_text", "")[:200]}
            log(ds, f"session FAILED ({st['why']}): not scored; rerun with --retry-failed")
        save(harness, "state.json", st)
    if st["stage"] == "session_done":
        snapshot_pipeline(Path(sess["sandbox"]), harness)
        rep = audit_mod.audit(harness)
        log(ds, f"audit: {rep['summary']} violations={rep['violations']}")
        st = {"stage": "audited", "void": bool(rep["violations"])}
        save(harness, "state.json", st)
    if st["stage"] == "audited":
        ensure_holder(ds, sess, caps, harness)  # a new one if the session's holder is gone
        eval_dir = sandbox.make_eval_dir(ds, args.split, sess["sid"], harness, cfg)
        t0 = time.time()
        inner = f"bash {sess['sandbox']}/pipeline/predict.sh {eval_dir}/images {eval_dir}/out/preds.jsonl"
        rc = step(
            sess, inner, caps["predict_minutes"], "predict", harness / "predict.log", str(eval_dir)
        )
        cancel_holder(sess["jobid"])
        st = {"stage": "predicted", "void": st.get("void", False), "predict_rc": rc,
              "predict_s": round(time.time() - t0, 1), "eval_dir": str(eval_dir)}  # fmt: skip
        save(harness, "state.json", st)
        log(ds, f"predict rc={rc} in {st['predict_s']}s")
    if st["stage"] == "predicted":
        eval_dir = Path(st["eval_dir"])
        dest = base / ds / f"{args.split}.jsonl"
        if st.get("void"):  # scored as a pipeline without any box (0), never skipped
            (eval_dir / "out" / "preds.jsonl").unlink(missing_ok=True)
        info = store_predictions(harness, eval_dir, args.split, dest)
        info["void"] = bool(st.get("void"))
        log(ds, f"stored {info}")
        time.sleep(5)
        res = json.loads((harness / "session_result.json").read_text())
        u = res.get("usage") or {}
        tin = sum(v for k, v in (u or {}).items() if k != "output_tokens") or (
            res["usage_live"]["total"] - res["usage_live"]["output"]
        )
        tout = u.get("output_tokens", res["usage_live"]["output"])
        record = {
            "dataset": ds, "sid": sess["sid"], "split": args.split, "tag": args.tag, "model": args.model,
            "jobid": sess["jobid"], "gpu_h_job": gpu_hours(sess["jobid"]),
            "session_wall_s": res["wall_s"], "stop": res["stop"], "num_turns": res.get("num_turns"),
            "tokens_in_incl_cache": tin, "tokens_out": tout, "usage": u, "usage_live": res["usage_live"],
            "cost_usd_equiv": res.get("cost_usd_equiv"), "predict_rc": st["predict_rc"],
            "predict_s": st["predict_s"], **info,
            "audit": json.loads((harness / "audit.json").read_text())["summary"],
        }  # fmt: skip
        with LOCK:
            with (base / "records.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            line = {"date": time.strftime("%Y-%m-%d"), "who": "A2",
                    "task": f"p40_builder session {args.tag} ({ds})", "model": args.model,
                    "input_tokens": tin, "output_tokens": tout, "usd_equiv": res.get("cost_usd_equiv")}  # fmt: skip
            with (common.USAGE / "subscription_usage.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
        shutil.rmtree(eval_dir, ignore_errors=True)
        save(harness, "state.json", {"stage": "done", "void": st.get("void", False)})
        log(ds, f"done: {record['gpu_h_job']} GPU-h, {tin + tout} tokens")
        return record
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", required=True, help="a,b | @file | dev | all")
    p.add_argument("--split", required=True, choices=["valid", "test"])
    p.add_argument("--tag", required=True)
    p.add_argument("--out", type=Path, default=common.CACHE / "builder")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default=None)
    p.add_argument("--stop-after", choices=["sandbox"], default=None)
    p.add_argument("--retry-failed", action="store_true", help="rerun sessions marked FAILED")
    p.add_argument(
        "--gate", action="store_true", help="start sessions only once <out>/<tag>/GO exists"
    )
    for k in ("max_tokens", "max_turns", "session_gpu_hours", "predict_minutes", "wall_hours"):
        p.add_argument(
            "--" + k.replace("_", "-"), type=float if "hours" in k else int, default=None
        )
    args = p.parse_args()
    args.out = args.out.resolve()
    cfg = sandbox.settings()
    args.model = args.model or cfg["model"]
    args.effort = args.effort or cfg["effort"]
    args.caps = {
        k: getattr(args, k)
        for k in ("max_tokens", "max_turns", "session_gpu_hours", "predict_minutes", "wall_hours")
    }
    (args.out / args.tag).mkdir(parents=True, exist_ok=True)
    (args.out / args.tag / f"run_args_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1)
    )
    todo = common.dataset_list(args.datasets)

    def one(ds):
        try:
            return run_dataset(ds, args, cfg)
        except Exception as e:  # keep the other datasets going; the state file allows a resume
            log(ds, f"ERROR {type(e).__name__}: {e}")
            return None

    import atexit

    atexit.register(cancel_all)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, cancel_all)
    with ThreadPoolExecutor(args.parallel) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()

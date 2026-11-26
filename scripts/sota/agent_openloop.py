"""Open-model version of the sandboxed zero-shot detection agent (workstream C).

Same tools (``agent_tools.py``), same session isolation (``agent_run.make_session``: image
copy + class names only), same prompts as the Claude / codex harness, but the model is an open
MLLM served by vLLM (OpenAI-compatible chat API with tool calling) and the loop is this script.
The model can only emit tool calls to the four tools; anything else is plain text. Images
returned by a tool (zoom, show_boxes) are given back in a user message right after the tool
messages (tool messages carry text only).

Runs inside the GPU job (``agent_openloop.sbatch``: SAM 3 server + vLLM on one GPU).
Outputs as ``agent_run.py``: ``<out>/<tag>/records.jsonl``, ``transcripts/``, and
``<out>/<tag>/<dataset>/<split>.jsonl`` predictions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_run import PROMPTS, ROOT, first_images, make_session, user_text, write_predictions
from agent_tools import TOOLS, Session

OAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["input_schema"],
        },
    }
    for t in TOOLS
]


def chat(endpoint: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=900) as r:
        return json.loads(r.read())


def strip_images(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = [
                {"type": "image_url", "image_url": "<image>"} if c.get("type") == "image_url" else c
                for c in m["content"]
            ]
        out.append(m)
    return out


def run_one(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    sess = Session(sdir)
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                for b64 in first_images(sess)
            ]
            + [{"type": "text", "text": user_text(sess, template)}],
        },
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    rec = {"tool_calls": [], "bad": [], "turns": 0, "nudges": 0, "errors": []}
    submitted = False
    t0 = time.time()
    for turn in range(args.max_turns + 1):
        # Turn cap reached without a submit: one last turn where only submit can be called.
        force = turn == args.max_turns or sess.calls >= sess.max_calls or rec["nudges"] >= 2
        if turn == args.max_turns:
            messages.append(
                {"role": "user", "content": "Turn budget exhausted: call submit now with your best detections."}
            )
            rec["forced_submit"] = True
        body = {
            "model": args.model,
            "messages": messages,
            "tools": OAI_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "submit"}} if force else "auto",
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "chat_template_kwargs": {"enable_thinking": args.thinking},
        }
        try:
            resp = chat(args.endpoint, body)
        except Exception as e:  # context overflow, server error: stop this image
            rec["errors"].append(f"{type(e).__name__}: {str(e)[:200]}")
            break
        rec["turns"] += 1
        for k in usage:
            usage[k] += resp.get("usage", {}).get(k, 0)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        amsg = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            amsg["tool_calls"] = calls
        messages.append(amsg)
        if not calls:
            if rec["nudges"] >= 2:
                break
            rec["nudges"] += 1  # 1st: a reminder; 2nd: the next turn can only call submit
            messages.append({"role": "user", "content": "Call the tools; finish with submit."})
            continue
        images = []
        for c in calls:
            name = c["function"]["name"]
            rec["tool_calls"].append(name)
            if name not in {t["name"] for t in TOOLS}:
                rec["bad"].append(name)
            try:
                a = json.loads(c["function"].get("arguments") or "{}")
                content, err = sess.call(name, a)
            except json.JSONDecodeError:
                content, err = (
                    [{"type": "text", "text": "Error: arguments are not valid JSON"}],
                    True,
                )
            text = "\n".join(x["text"] for x in content if x["type"] == "text")
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            images += [x for x in content if x["type"] == "image"]
            if name == "submit" and not err:
                submitted = True
        if images:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Images returned by the tool calls above:"}
                    ]
                    + [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{x['mimeType']};base64,{x['data']}"},
                        }
                        for x in images
                    ],
                }
            )
        if submitted or turn == args.max_turns:
            break
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["usage"] = usage
    rec["audit_ok"] = not rec["bad"]
    tlog.write_text("\n".join(json.dumps(m) for m in strip_images(messages)) + "\n")
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True, help="http://host:port/v1")
    p.add_argument("--server", required=True, help="SAM 3 server host:port")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--tag", required=True)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--max-calls", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--system", default=str(PROMPTS / "system_v1.md"))
    p.add_argument("--user", default=str(PROMPTS / "user_v1.txt"))
    p.add_argument("--out", type=Path, default=ROOT / "cache/sota/agent_c")
    p.add_argument("--prior", type=Path, default=None, help="C2: fusion predictions dir (five)")
    p.add_argument("--prior-k", type=int, default=40)
    args = p.parse_args()

    system, template = Path(args.system).read_text(), Path(args.user).read_text()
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
    n_done = [0]

    def one(item):
        ds, iid = item
        name = f"{ds}__{iid.replace('/', '_')}"
        sdir = make_session(
            ds, args.split, iid, args.server, args.max_calls, args.prior, args.prior_k
        )
        try:
            rec = run_one(sdir, args, system, template, base / "transcripts" / f"{name}.jsonl")
            sub = sdir / "submission.json"
            rec["submitted"] = sub.exists()
            rec["submission"] = json.loads(sub.read_text()) if sub.exists() else None
            tl = sdir / "tool_log.jsonl"
            if tl.exists():
                shutil.copyfile(tl, base / "transcripts" / f"{name}.tools.jsonl")
        finally:
            shutil.rmtree(sdir, ignore_errors=True)
        rec.update(dataset=ds, image_id=iid, image_id_full=f"{ds}/{iid}", model_id=args.model)
        with lock:
            with rec_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            n_done[0] += 1
            print(
                f"[{n_done[0]}/{len(todo)}] {ds} {iid}: submitted={rec['submitted']} "
                f"n={len((rec['submission'] or {}).get('boxes', []))} calls={len(rec['tool_calls'])} "
                f"turns={rec['turns']} in={rec['usage']['prompt_tokens']} "
                f"out={rec['usage']['completion_tokens']} {rec['wall_s']}s {rec['errors'][:1]}",
                flush=True,
            )

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    write_predictions(base, args.split)


if __name__ == "__main__":
    main()

"""Tables and figures of the agent section of the report (``scripts/report_sections/agents.py``).

Everything is read from files written by the runs: ``cache/rf100vl/agent_c/<tag>/`` (``run_args.json``,
``records.jsonl``, ``transcripts/``) and the results JSONs of ``results/metrics/``. No model call.
Builds on ``viz`` (imported, never edited).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from ovannot.rf100vl import viz
from ovannot.rf100vl.viz import CACHE, _records, _show_b64, gt, match, md, top

ROOT = Path(__file__).resolve().parents[3]
METRICS = ROOT / "results" / "metrics"
MODELS = {  # short key in run tags -> display name
    "opus": "Claude Opus 5.5",
    "astra": "GPT-6.2-astra",
    "ml4": "Mistral Large 4",
    "glm": "GLM 5.3 flash",
    "q122": "Qwen3.5-122B",
}
SETTINGS = {
    "s0": "0-shot (`zero_shot`)",
    "s1": "1-shot (`few_shot`)",
    "s1c": "1-shot + crops (`few_shot`)",
}


def res(name: str) -> dict | None:
    f = METRICS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def tokens(rec: dict) -> tuple[int, int, int]:
    """(input tokens incl. cached, of which cached, output tokens) of one record, whatever the
    backend: Claude (input + cache creation + cache read), Codex (input incl. cached), open loop."""
    u = rec.get("usage") or {}
    if "cache_read_input_tokens" in u:
        cached = u.get("cache_read_input_tokens", 0)
        tin = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + cached
    else:
        tin, cached = u.get("input_tokens", 0), u.get("cached_input_tokens", 0)
    return tin, cached, u.get("output_tokens", 0)


def run_args(tag: str) -> dict:
    f = CACHE / "agent_c" / tag / "run_args.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _status(tag: str) -> dict:
    """Per-run counts over its records: boxes by IoU-0.5 status, GT, misses, tool calls."""
    recs = list(_records(tag).values())
    out = {"images": len(recs), "tp": 0, "cls": 0, "dup": 0, "fp": 0, "gt": 0, "sub": 0}
    for r in recs:
        sub = (r.get("submission") if r.get("audit_ok") else None) or {
            "boxes": [],
            "scores": [],
            "labels": [],
        }
        b, _s, lab = top(sub, 500)
        gtb, gtl = gt(r["dataset"], r["image_id"])
        st = match(b, lab, gtb, gtl, 0.5)
        for k in ("tp", "cls", "dup", "fp"):
            out[k] += st.count(k)
        out["gt"] += len(gtl)
        out["sub"] += len(b)
    out["miss"] = out["gt"] - out["tp"]
    return out


def run_stats(runs: list[tuple[str, str]]) -> None:
    """What each run did, per image (means over its images): completeness, boxes, tool calls,
    tool errors, turns, time, tokens, $."""
    lines = [
        "| run | images (audit ok / submitted / empty) | boxes submitted / GT boxes | tool calls "
        "(detect, zoom, show_boxes) | tool errors | wall s (mean, max) | input tokens (cached) "
        "| output tokens | $ per image |",
        "|---|---|---|---|---:|---|---|---:|---:|",
    ]
    for label, tag in runs:
        recs = list(_records(tag).values())
        if not recs:
            lines.append(f"| {label} | (not run: `{tag}`) | | | | | | | |")
            continue
        n = len(recs)
        subs = [
            ((r.get("submission") or {}) if r.get("audit_ok") else {}).get("boxes", [])
            for r in recs
        ]
        ngt = [len(gt(r["dataset"], r["image_id"])[1]) for r in recs]
        calls = [c.split("__")[-1].split(".")[-1] for r in recs for c in r.get("tool_calls", [])]
        cnt = {k: calls.count(k) for k in ("detect", "zoom", "show_boxes")}
        errs = sum(
            bool(t.get("error"))
            for r in recs
            for t in viz._tool_log(tag, r["dataset"], r["image_id"])
        )
        wall = [r.get("wall_s", np.nan) for r in recs]
        tk = np.array([tokens(r) for r in recs], float)
        usd = [
            r.get("api_usd") if r.get("api_usd") is not None else r.get("cost_usd") for r in recs
        ]
        usd = [u for u in usd if u is not None]
        usd_s = f"{np.mean(usd):.3f}" if usd else "–"
        lines.append(
            f"| {label} | {n} ({sum(bool(r.get('audit_ok')) for r in recs)} / "
            f"{sum(bool(r.get('submitted')) for r in recs)} / {sum(not s for s in subs)}) "
            f"| {sum(map(len, subs)) / n:.1f} / {sum(ngt) / n:.1f} "
            f"| {sum(cnt.values()) / n:.1f} ({', '.join(f'{v / n:.1f}' for v in cnt.values())}) "
            f"| {errs} | {np.nanmean(wall):.0f}, {np.nanmax(wall):.0f} "
            f"| {tk[:, 0].mean():,.0f} ({tk[:, 1].mean():,.0f}) | {tk[:, 2].mean():,.0f} | {usd_s} |"
        )  # fmt: skip
    md(
        "\n".join(lines)
        + "\n\n*Empty*: no box submitted (or a void audit). *Tool errors*: calls the tool refused "
        "(tool logs). Tokens per image, summed over the turns (each turn re-sends the "
        "conversation; *cached* = input read from the provider's prompt cache: Claude cache "
        "reads, Codex cached input; vLLM reports none). *$ per image*: Mistral API list price "
        "upper bound (`api_usd`) or, for Claude, the CLI's API-equivalent `total_cost_usd` "
        "(subscription, not billed); Codex reports no price. Source: "
        "`cache/rf100vl/agent_c/<tag>/records.jsonl`, `transcripts/*.tools.jsonl`."
    )


def failure_modes(runs: list[tuple[str, str]]) -> None:
    """Submitted boxes by status at IoU 0.5 (``viz.match``), summed over each run's images."""
    lines = [
        "| run | GT boxes | submitted | true positives | wrong class | duplicate | background / "
        "loose | missed GT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, tag in runs:
        s = _status(tag)
        if not s["images"]:
            continue
        lines.append(
            f"| {label} | {s['gt']} | {s['sub']} | {s['tp']} | {s['cls']} | {s['dup']} | {s['fp']} "
            f"| {s['miss']} |"
        )
    md(
        "\n".join(lines)
        + "\n\nAll submitted boxes, greedy matching by score at IoU ≥ 0.5 (`viz.match`): *wrong "
        "class* = IoU ≥ 0.5 with a GT box of another class only; *duplicate* = a second box on a "
        "GT box already matched; *background / loose* = no GT box at IoU ≥ 0.5 (an unlabelled "
        "object, background, or a box too loose). The mAP also counts the IoU 0.55-0.95 "
        "thresholds and the ranking; this table only says where the boxes went."
    )


def grid(
    title: str,
    rows: list[tuple[str, dict[str, str]]],
    cols: list[tuple[str, str]],
    key: str = "mAP",
) -> None:
    """A table of stored results: one row per label, one column per (header, results name)
    pattern; ``rows`` = [(label, {column header: results name})]."""
    lines = [f"| {title} | " + " | ".join(h for h, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    for label, names_ in rows:
        cells = []
        for h, _ in cols:
            r = res(names_[h]) if names_.get(h) else None
            cells.append(f"{r['summary'][key]:.2f}" if r else "–")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    md("\n".join(lines))


# ---- traces -------------------------------------------------------------------------------
def _events(tag: str, ds: str, iid: str) -> list[dict]:
    f = CACHE / "agent_c" / tag / "transcripts" / f"{ds}__{iid.replace('/', '_')}.jsonl"
    out = []
    for x in f.read_text().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    return out


def first_message(tag: str, ds: str, iid: str, width: int = 420) -> None:
    """The first message of a run, rebuilt with the harness's own code (``make_session`` with the
    run's settings, ``user_text``, ``first_images``): the text and every image, as sent."""
    import shutil

    from ovannot.rf100vl.agent.run import first_images, make_session, user_text
    from ovannot.rf100vl.agent.tools import Session

    a = run_args(tag)
    view = {"coords": a.get("coords", "pixel"), "ruler": a.get("ruler", False)}
    view.update(example_crops=a.get("example_crops", False), max_turns=a.get("max_turns", 0))
    if a.get("max_side"):
        view["max_side"] = a["max_side"]
    if a.get("max_mp"):
        view["max_mp"] = a["max_mp"]
    split = iid.split("/")[0]
    sdir = make_session(
        ds, split, iid, "-", int(a["max_calls"]), shots=int(a.get("shots", 0)), view=view
    )
    try:
        sess = Session(sdir)
        text = user_text(sess, (ROOT / a["user"]).read_text())
        imgs = first_images(sess)
    finally:
        shutil.rmtree(sdir, ignore_errors=True)
    md(f"**First message** (`{Path(a['user']).name}`, {len(imgs)} image(s), then this text):\n\n"
       f"```text\n{text}```")  # fmt: skip
    for b in imgs:
        _show_b64(b, width=width)


def claude_trace(tag: str, ds: str, iid: str, width: int = 420, chars: int = 1500) -> None:
    """A Claude Code (stream-json) run, in order: the model's text, each tool call with its
    arguments and its full answer (text and images exactly as returned), the final result."""
    ev = _events(tag, ds, iid)
    rec = _records(tag).get(f"{ds}/{iid}", {})
    tin, cached, tout = tokens(rec)
    md(
        f"**`{tag}`** on `{ds}` `{iid}`: model `{rec.get('model_id')}`, {rec.get('num_turns')} "
        f"turns, {len(rec.get('tool_calls', []))} tool calls, {rec.get('wall_s')} s, "
        f"{tin:,} input tokens ({cached:,} cached), {tout:,} output tokens, API-equivalent "
        f"${rec.get('cost_usd') or 0:.3f}."
    )
    k = 0
    for e in ev:
        if e.get("type") == "assistant":
            for blk in e.get("message", {}).get("content", []):
                if blk.get("type") == "text" and blk.get("text", "").strip():
                    t = blk["text"].strip()
                    md("> " + (t[:chars] + " …" if len(t) > chars else t).replace("\n", "\n> "))
                elif blk.get("type") == "tool_use":
                    k += 1
                    md(f"**{k}. `{blk['name'].replace('mcp__det__', '')}`** "
                       f"`{json.dumps(blk.get('input'))[:1500]}`")  # fmt: skip
        elif e.get("type") == "user":
            for blk in e.get("message", {}).get("content", []):
                if blk.get("type") != "tool_result":
                    continue
                content = blk.get("content")
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                for c in content or []:
                    if c.get("type") == "text":
                        md(f"```text\n{c['text'][:4000]}\n```")
                    elif c.get("type") == "image":
                        src = c.get("source", {})
                        if src.get("data"):
                            _show_b64(src["data"], width=width)
        elif e.get("type") == "result":
            md(f"*Result*: `{e.get('subtype')}`, {e.get('num_turns')} turns.")


def codex_trace(tag: str, ds: str, iid: str, width: int = 420, chars: int = 1500) -> None:
    """A Codex (``codex exec --json``) run, in order: agent messages, each MCP tool call with its
    arguments and its full answer (images decoded from the event log). Codex does not log the
    reasoning text."""
    ev = _events(tag, ds, iid)
    rec = _records(tag).get(f"{ds}/{iid}", {})
    tin, cached, tout = tokens(rec)
    md(
        f"**`{tag}`** on `{ds}` `{iid}`: {len(rec.get('tool_calls', []))} tool calls, "
        f"{rec.get('wall_s')} s, {tin:,} input tokens ({cached:,} cached), {tout:,} output tokens."
    )
    k = 0
    for e in ev:
        if e.get("type") != "item.completed":
            continue
        it = e.get("item", {})
        ty = it.get("type") or it.get("item_type")
        if ty == "agent_message" and (it.get("text") or "").strip():
            t = it["text"].strip()
            md("> " + (t[:chars] + " …" if len(t) > chars else t).replace("\n", "\n> "))
        elif ty == "mcp_tool_call":
            k += 1
            md(f"**{k}. `{it.get('tool')}`** `{json.dumps(it.get('arguments'))[:1500]}`")
            result = it.get("result") or {}
            for c in result.get("content", []) or []:
                if c.get("type") == "text":
                    md(f"```text\n{c['text'][:4000]}\n```")
                elif c.get("type") == "image" and c.get("data"):
                    _show_b64(c["data"], width=width)


def open_trace(tag: str, ds: str, iid: str, chars: int = 600) -> None:
    """An open-loop (vLLM / Mistral API) run: ``viz.agent_open_trace`` (images not stored)."""
    viz.agent_open_trace(tag, ds, iid, chars=chars)


def trace(tag: str, ds: str, iid: str, **kw) -> None:
    """The full trace of one run, whatever its backend."""
    agent = run_args(tag).get("agent")
    fn = {"claude": claude_trace, "codex": codex_trace}.get(agent, open_trace)
    fn(tag, ds, iid, **kw)


def submission(tag: str, ds: str, iid: str, label: str, n: int | str = "gt") -> None:
    """The run's submission on its image next to the ground truth (``viz.compare``)."""
    viz.PIPES.setdefault(label, f"agent_c/{tag}")
    viz.compare([(ds, iid)], [label], n=n, show_labels=True, label_len=18, col_w=4.6, max_side=900)


def b64_png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()

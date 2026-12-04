"""Notebook tables of p40_builder (the agent that builds a pipeline from the 10 shots).

Reads only files written by scripts: results/metrics/*.json (ovannot.rf100vl.evaluate),
cache/rf100vl/builder/<tag>/records.jsonl and <dataset>/harness/{audit.json, tool_log.jsonl,
models.jsonl, pipeline/README.md, session_result.json} (ovannot.rf100vl.builder.run).
"""

from __future__ import annotations

import json

from ovannot.rf100vl import common
from ovannot.rf100vl.viz import md

BASE = common.CACHE / "builder"


def records(tag: str) -> dict[str, dict]:
    f = BASE / tag / "records.jsonl"
    out = {}
    for line in f.read_text().splitlines() if f.exists() else []:
        r = json.loads(line)
        out[r["dataset"]] = r  # the last record of a dataset wins
    return out


def _per_ds(name: str) -> dict[str, float]:
    f = common.METRICS / f"{name}.json"
    if not f.exists():
        return {}
    return {d: 100 * m["mAP"] for d, m in json.loads(f.read_text())["per_dataset"].items()}


def _f(x, nd=1) -> str:
    return "" if x is None else f"{x:.{nd}f}"


def results(tag: str, split: str = "valid", group: str = "dev", refs: dict | None = None) -> None:
    """Per dataset: builder mAP vs references on the same images (all, and the odd half that no
    pipeline used for selection), GPU-h, tokens, turns, wall time, stop reason, audit."""
    refs = refs or {
        "fs_top": "p40ref_fs_top",
        "p20 ft-L": "p40ref_ft_l_v2",
        "five (0-shot)": "p40ref_five",
    }
    sfx = f"_{group}_{split}"
    cols = {"builder": _per_ds(f"p40_{tag}{sfx}"), "builder odd": _per_ds(f"p40_{tag}{sfx}_odd")}
    for k, v in refs.items():
        cols[k] = _per_ds(v + sfx)
        cols[k + " odd"] = _per_ds(v + sfx + "_odd")
    cols = {k: v for k, v in cols.items() if v}
    recs = records(tag)
    head = ["dataset", *cols, "GPU-h", "tokens in (incl. cache)", "tokens out", "turns",
            "session min", "stop", "audit"]  # fmt: skip
    rows = []
    keep = sorted(cols.get("builder") or recs)  # the same datasets in every column and mean
    for d in keep:
        r = recs.get(d, {})
        a = r.get("audit", {})
        rows.append(
            [d[:28]]
            + [_f(c.get(d)) for c in cols.values()]
            + [_f(r.get("gpu_h_job"), 2), f"{r.get('tokens_in_incl_cache', 0) / 1e6:.2f}M",
               f"{r.get('tokens_out', 0) / 1e3:.0f}k", str(r.get("num_turns") or ""),
               _f((r.get("session_wall_s") or 0) / 60, 0), str(r.get("stop") or "agent ended"),
               "VOID" if r.get("void") else f"ok ({a.get('denied_calls', 0)} denied)"]
        )  # fmt: skip
    if rows:
        mean = ["**mean**"] + [
            _f(sum(c[d] for d in keep) / len(keep)) if all(d in c for d in keep) else ""
            for c in cols.values()
        ]
        tot = [sum(r.get("gpu_h_job") or 0 for r in recs.values()),
               sum(r.get("tokens_in_incl_cache", 0) for r in recs.values()),
               sum(r.get("tokens_out", 0) for r in recs.values())]  # fmt: skip
        mean += [_f(tot[0], 2), f"{tot[1] / 1e6:.2f}M", f"{tot[2] / 1e3:.0f}k", "", "", "", ""]
        rows.append(mean)
    ff = BASE / tag / "records_failed.jsonl"
    failed = (
        sorted({json.loads(x)["dataset"] for x in ff.read_text().splitlines()})
        if ff.exists()
        else []
    )
    note = f"\n\nNot run (session FAILED, not scored): {', '.join(failed)}." if failed else ""
    md("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
       + "\n".join("| " + " | ".join(r) + " |" for r in rows) + note)  # fmt: skip


def audit(tag: str) -> None:
    """The automatic audit of each session (audit.py): violations, denied calls, mentions."""
    rows = []
    for ds_dir in sorted((BASE / tag).glob("*/harness")):
        f = ds_dir / "audit.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        s = a["summary"]
        denied = sorted({x["reason"][:40] for x in a.get("denied", [])})
        rows.append([ds_dir.parent.name[:28], str(s["violations"]), str(s["tool_calls"]),
                     str(s["denied_calls"]), str(s["blocked_web_attempts"]),
                     str(s["outside_path_mentions"]), f"{s['term_hits_input']} / {s['term_hits_result']}",
                     "; ".join(denied) or "-"])  # fmt: skip
    head = ["dataset", "violations", "tool calls", "denied", "blocked-web attempts",
            "outside-path mentions", "benchmark terms (inputs / results)", "denial reasons"]  # fmt: skip
    md("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
       + "\n".join("| " + " | ".join(r) + " |" for r in rows))  # fmt: skip


def tools(tag: str) -> None:
    """Tool use per session: MCP calls by kind, models downloaded (with licence), web calls."""
    rows = []
    for ds_dir in sorted((BASE / tag).glob("*/harness")):
        tl, hl = ds_dir / "tool_log.jsonl", ds_dir / "hook_log.jsonl"
        kinds: dict = {}
        for line in tl.read_text().splitlines() if tl.exists() else []:
            k = json.loads(line)["tool"]
            kinds[k] = kinds.get(k, 0) + 1
        web = {"WebSearch": 0, "WebFetch": 0}
        for line in hl.read_text().splitlines() if hl.exists() else []:
            r = json.loads(line)
            if r["tool"] in web:
                web[r["tool"]] += 1
        mf = ds_dir / "models.jsonl"
        models = [json.loads(x) for x in mf.read_text().splitlines()] if mf.exists() else []
        rows.append([ds_dir.parent.name[:28], ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())),
                     f"{web['WebSearch']} / {web['WebFetch']}",
                     "; ".join(f"{m['repo_id']} ({m.get('license')})" for m in models) or "-"])  # fmt: skip
    head = ["dataset", "MCP calls", "WebSearch / WebFetch", "models downloaded (licence)"]
    md("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
       + "\n".join("| " + " | ".join(r) + " |" for r in rows))  # fmt: skip


def built(tag: str, dataset: str, chars: int = 2500) -> None:
    """What the agent built: its pipeline/README.md (truncated) and its final message."""
    h = BASE / tag / dataset / "harness"
    readme = h / "pipeline" / "README.md"
    text = (
        readme.read_text(errors="replace")[:chars] if readme.exists() else "(no pipeline/README.md)"
    )
    res = h / "session_result.json"
    final = json.loads(res.read_text()).get("final_text", "") if res.exists() else ""
    md(f"**{dataset}**: agent's `pipeline/README.md`\n\n> " + text.replace("\n", "\n> ")
       + ("\n\n**Final message** (truncated)\n\n> " + final[:1200].replace("\n", "\n> ") if final else ""))  # fmt: skip


def projection(tag: str, n: int = 20) -> None:
    """Mean cost per dataset of the pilot and the projection for n datasets."""
    recs = list(records(tag).values())
    if not recs:
        md("(no session yet)")
        return
    k = len(recs)
    g = sum(r.get("gpu_h_job") or 0 for r in recs) / k
    ti = sum(r.get("tokens_in_incl_cache", 0) for r in recs) / k
    to = sum(r.get("tokens_out", 0) for r in recs) / k
    w = sum((r.get("session_wall_s") or 0) for r in recs) / k / 3600
    md(f"Pilot: {k} datasets, per dataset {g:.2f} GPU-h, {ti / 1e6:.2f}M tokens in (incl. cache), "
       f"{to / 1e3:.0f}k out, {w:.2f} h of session. Projection for {n} datasets: {n * g:.0f} GPU-h, "
       f"{n * (ti + to) / 1e6:.1f}M tokens, {n * w / 2:.0f} h wall with 2 sessions in parallel "
       "(queue waits not included).")  # fmt: skip


def sandbox_files(tag: str, dataset: str, k: int = 15) -> None:
    """The largest files the agent left in its sandbox (weights, code, logs)."""
    f = BASE / tag / dataset / "harness" / "sandbox_files.json"
    if not f.exists():
        return
    files = sorted(json.loads(f.read_text()), key=lambda x: -x["bytes"])[:k]
    md("\n".join(f"- `{x['path']}` {x['bytes'] / 1e6:.1f} MB" for x in files))

"""Regenerate the leaderboard from the runs' metrics.json files (never edit it by hand).

Usage::

    uv run python scripts/make_leaderboard.py

Reads ``results/runs/*/metrics.json`` and keeps, for each (pipeline, dataset group, setting,
subset), the latest run. Writes:

- ``results/leaderboard.md``: one row per pipeline and dataset, plus the mean of each run;
- the index section of ``pipelines/README.md`` (one line per pipeline: best mean mAP);
- section 9 of each pipeline README (its own rows).

The leaderboard also ranks the RF100-VL state of the art (published numbers and our
``scripts/sota`` test results) from ``results/rf100vl_sota.json``.

Settings and subsets are never mixed in one table (README, "Reading the leaderboard").
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run as a script, the package may not be installed

from ovannot.utils.io import read_json  # noqa: E402

RUN_NAME = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<pipeline>.+)_(?P<hash>[0-9a-f]{8})$")
COLUMNS = {  # task -> (header, metrics.json key); the first one is the headline metric
    "detection": [
        ("mAP", "mAP"),
        ("AP50", "AP50"),
        ("P@0.5", "precision@0.5"),
        ("R@0.5", "recall@0.5"),
        ("F1@0.5", "f1@0.5"),
    ],
    "classification": [
        ("Accuracy", "accuracy"),
        ("Closed acc.", "closed_accuracy"),
        ("Macro-F1", "macro_f1"),
        ("None F1", "none_f1"),
        ("AuPR", "aupr"),
    ],
}


def header(task: str) -> str:
    names = " | ".join(h for h, _ in COLUMNS[task])
    return (
        f"| Pipeline | Dataset | Domain | Images | {names} "
        "| s/img mean | s/img p95 | calls/img | failures | Run |\n"
        "|---|---|---|---:|" + "---:|" * (len(COLUMNS[task]) + 4) + "---|"
    )


def latest_runs(runs_root: Path) -> list[tuple[Path, dict]]:
    by_key: dict[tuple, tuple[Path, dict]] = {}
    for path in sorted(runs_root.glob("*/metrics.json")):
        if not RUN_NAME.match(path.parent.name):
            continue
        m = read_json(path)
        key = (m["pipeline"], m["dataset_group"], m["setting"], m["subset"])
        if key not in by_key or _when(path.parent, m) > _when(*by_key[key]):
            by_key[key] = (path.parent, m)
    return [by_key[k] for k in sorted(by_key)]


def _when(run_dir: Path, m: dict) -> tuple[str, str]:
    return (m.get("finished", run_dir.name[:10]), run_dir.name)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def task_of(m: dict) -> str:
    return m.get("task", "detection")  # runs before 2026-10-28 evening were all detection


def rows(run_dir: Path, m: dict) -> list[str]:
    cols = COLUMNS[task_of(m)]
    out = []
    for name, d in m["per_dataset"].items():
        c = d["cost"]
        values = " | ".join(pct(d[k]) for _, k in cols)
        out.append(
            f"| `{m['pipeline']}` | {name} | {d['domain']} | {d['n_images']} | {values} "
            f"| {c['time_per_image_s']['mean']:.2f} | {c['time_per_image_s']['p95']:.2f} "
            f"| {c['model_calls_per_image']:.1f} | {pct(d['failure_rate'])}% | `{run_dir.name}` |"
        )
    mean = m["mean"]
    values = " | ".join(
        f"**{pct(mean[k])}**" if i == 0 else pct(mean[k]) for i, (_, k) in enumerate(cols)
    )
    out.append(
        f"| `{m['pipeline']}` | **mean of {len(m['per_dataset'])}** | | | {values} | | | | | |"
    )
    return out


def tables(runs: list[tuple[Path, dict]], pipeline: str | None = None) -> str:
    sections: dict[tuple[str, str, str], list[str]] = {}
    for run_dir, m in runs:
        if pipeline is None or m["pipeline"] == pipeline:
            key = (task_of(m), m["setting"], m["subset"])
            sections.setdefault(key, []).extend(rows(run_dir, m))
    if not sections:
        return "_No run yet._"
    parts = []
    for (task, setting, subset), lines in sorted(sections.items()):
        parts.append(f"**{task.capitalize()}, setting `{setting}`, subset `{subset}`** (in %)\n")
        parts.append("\n".join([header(task), *lines]) + "\n")
    return "\n".join(parts).strip()


def sota_section(path: Path, results: Path) -> str:
    """Ranked tables, per setting, of published RF100-VL test numbers and ours (mAP read from
    ``scripts/sota/evaluate.py`` result files). Missing result files are skipped."""
    spec = read_json(path)
    parts = ["## RF100-VL test (100 datasets): state of the art and ours\n"]
    for setting in spec["settings"].values():
        entries = [
            (
                e["mAP"],
                e["method"] + (f" ({e['note']})" if e.get("note") else ""),
                e["source"],
                False,
            )
            for e in setting["published"]
        ]
        for e in setting["ours"]:
            f = results / e["result"]
            if f.exists():
                mean = read_json(f)["summary"]["mAP"]
                entries.append((mean, f"**Ours:** {e['method']}", f"`{f.relative_to(ROOT)}`", True))
        entries.sort(key=lambda x: -x[0])
        parts.append(f"**{setting['title'].capitalize()}**, mean mAP (in %)\n")
        lines = ["| Rank | Method | mAP | Source |", "|---:|---|---:|---|"]
        lines += [
            f"| {i} | {name} | {f'**{v:.2f}**' if ours else f'{v:.1f}'} | {src} |"
            for i, (v, name, src, ours) in enumerate(entries, 1)
        ]
        parts.append("\n".join(lines) + "\n")
    parts.append(spec["context"] + "\n")
    return "\n".join(parts)


def replace_block(path: Path, name: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- BEGIN {name}[^\n]*-->\n).*?(<!-- END {name} -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"{path}: no '{name}' block")
    path.write_text(pattern.sub(lambda mt: mt.group(1) + body + "\n" + mt.group(2), text))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--private",
        action="store_true",
        help="proprietary runs: read results/runs_private, write results/leaderboard_private/ "
        "only (both git-ignored); READMEs are left alone",
    )
    args = parser.parse_args(argv)
    if args.private:
        runs = latest_runs(ROOT / "results" / "runs_private")
        out = ROOT / "results" / "leaderboard_private" / "leaderboard.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "# Leaderboard (private datasets)\n\n" + tables(runs) + "\n", encoding="utf-8"
        )
        print(f"{len(runs)} private run(s) -> {out.relative_to(ROOT)}")
        return 0
    runs = latest_runs(ROOT / "results" / "runs")
    board = ROOT / "results" / "leaderboard.md"
    board.write_text(
        "# Leaderboard\n\n"
        "Generated by `scripts/make_leaderboard.py` from `results/runs/*/metrics.json` and "
        "`results/rf100vl_sota.json`; never "
        "edit by hand. How to read it: [README](../README.md#reading-the-leaderboard).\n\n"
        + sota_section(
            ROOT / "results" / "rf100vl_sota.json", ROOT / "research/rf100vl_sota/results"
        )
        + "\n## Repository pipelines (`results/runs`)\n\n"
        + tables(runs)
        + "\n",
        encoding="utf-8",
    )
    best: dict[str, tuple[float, str, str]] = {}
    for _, m in runs:
        metric_name, key = COLUMNS[task_of(m)][0]
        label = f"{m['setting']}, {m['subset']}"
        value = m["mean"][key]
        if m["pipeline"] not in best or value > best[m["pipeline"]][0]:
            best[m["pipeline"]] = (value, metric_name, label)
    index = ["| Pipeline | Best mean (headline metric) | Setting, subset |", "|---|---:|---|"]
    index += [
        f"| [`{p}`]({p}/) | {pct(v)} ({name}) | {lbl} |"
        for p, (v, name, lbl) in sorted(best.items())
    ]
    replace_block(
        ROOT / "pipelines" / "README.md",
        "pipelines-index",
        "\n".join(index) if best else "_No pipeline has been run yet._",
    )
    for readme in sorted((ROOT / "pipelines").glob("[!_]*/README.md")):
        replace_block(readme, "results", tables(runs, readme.parent.name))
    print(f"{len(runs)} run(s) -> {board.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Regenerate the leaderboard from the runs' metrics.json files (never edit it by hand).

Usage::

    uv run python scripts/make_leaderboard.py

Reads ``results/runs/*/metrics.json`` and keeps, for each (pipeline, dataset group, setting,
subset), the latest run. Writes:

- ``results/leaderboard.md``: one row per pipeline and dataset, plus the mean of each run;
- the index section of ``pipelines/README.md`` (one line per pipeline: best mean mAP);
- the results section of each pipeline README (its own rows).

The RF100-VL part (published numbers and our pipelines, full test and mini-tests) is built from
``results/leaderboard.yaml`` and the results JSONs of ``results/metrics/``; the results block of
each recipe pipeline's README (``pipelines/<id>/recipe.yaml``) from its ``evaluate`` steps.

Settings and subsets are never mixed in one table (README, "Reading the leaderboard").
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run as a script, the package may not be installed

from ovannot.utils.io import read_json  # noqa: E402

METRICS = ROOT / "results" / "metrics"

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


def metrics(rel: str) -> dict:
    return read_json(METRICS / rel)["summary"]


def gpu_cost() -> dict[str, float]:
    """B200 GPU-seconds per image by results file (``ovannot.rf100vl.analysis.efficiency``)."""
    f = METRICS / "efficiency.json"
    if not f.exists():
        return {}
    return {
        p["results"] + ".json": p["gpu_s_per_image"]
        for p in read_json(f)["pipelines"]
        if p.get("gpu_s_per_image") is not None
    }


def link(pid: str, prefix: str = "../pipelines/") -> str:
    """``p10_fusion:top`` links to the pipeline folder, shown with its variant."""
    return f"[`{pid}`]({prefix}{pid.partition(':')[0]}/)"


EVAL_NAMES = {"test": "full test", "mt5": "mini-test mt5", "mt2": "mini-test mt2", "valid": "dev"}


def fusion_rows(folder: Path) -> list[tuple[str, dict, str, str]]:
    """(variant, variant spec, evaluation set, results file) of a fusion pipeline, stored only."""
    v = yaml.safe_load((folder / "variants.yaml").read_text())["variants"]
    return [
        (name, spec, ev, f)
        for name, spec in v.items()
        for ev, f in spec.get("eval", {}).items()
        if f and (METRICS / f).exists()
    ]


def fusion_results(folder: Path) -> str:
    """Results block of the fusion pipeline's README: one row per variant and evaluation set."""
    cost = gpu_cost()
    lines = [
        "| Variant | Setting | Sources (weight) | Evaluation set | mAP | AP50 | GPU-s/img "
        "| Results JSON |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for name, spec, ev, f in fusion_rows(folder):
        s = metrics(f)
        src = ", ".join(f"{k}:{w:g}" for k, w in spec["src"].items())
        src += " → judge" if spec.get("judge") else ""
        c = cost.get(f)
        lines.append(
            f"| `{name}` | {spec['setting']} | {src} | {EVAL_NAMES.get(ev, ev)} "
            f"| **{s['mAP']:.2f}** | {s['AP50']:.2f} | {f'{c:.2f}' if c else ''} "
            f"| [`{f}`](../../results/metrics/{f}) |"
        )
    return "\n".join(lines)


def rf100vl_sections(spec: dict) -> str:
    """One table per section of ``results/leaderboard.yaml``; sections with published numbers
    are ranked together with them, the mini-test ones show how many images each row covers."""
    cost = gpu_cost()
    parts = []
    for sec in spec["sections"]:
        entries = []
        for e in sec.get("published", []):
            name = e["method"] + (f" ({e['note']})" if e.get("note") else "")
            entries.append(
                (
                    e["mAP"],
                    f"| {{rank}} | {name} | published | {e['mAP']:.1f} | | | | {e['source']} |",
                )
            )
        for r in sec["rows"]:
            s = metrics(r["result"])
            c = cost.get(r["result"])
            entries.append(
                (
                    s["mAP"],
                    f"| {{rank}} | **Ours:** {r['method']} | {link(r['pipeline'])} "
                    f"| **{s['mAP']:.2f}** "
                    f"| {s['AP50']:.2f} | {s['n_datasets']} | {f'{c:.2f}' if c else ''} "
                    f"| [`{r['result']}`](metrics/{r['result']}) |",
                )
            )
        entries.sort(key=lambda x: -x[0])
        head = (
            "| Rank | Method | Pipeline | mAP | AP50 | Datasets | GPU-s/img | Source |\n"
            "|---:|---|---|---:|---:|---:|---:|---|"
        )
        lines = [line.format(rank=i) for i, (_, line) in enumerate(entries, 1)]
        parts.append(f"### {sec['title']}\n\n{sec['about']}\n\n" + "\n".join([head, *lines]) + "\n")
    parts.append(f"_{spec['context']}_\n")
    return "\n".join(parts)


def recipe_results(pid: str) -> str:
    """Results block of a recipe pipeline's README: every evaluate step with a stored result."""
    sys.path.insert(0, str(ROOT / "src"))
    from ovannot.rf100vl.recipe import expand, load_recipe

    own = [s["evaluate"] for s in load_recipe(pid).get("steps", []) if "evaluate" in s]
    cost = gpu_cost()
    lines = [
        "| Output | Evaluation set | mAP | AP50 | Held-out mAP | GPU-s/img | Results JSON |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for a in own:
        if not a.get("expect"):
            continue
        s = metrics(a["expect"])
        ev = f"mini-test {a['images']}" if a.get("images") else "full test"
        c = cost.get(a["expect"])
        lines.append(
            f"| `{a['pred']}` | {ev} ({s['n_datasets']} datasets) | **{s['mAP']:.2f}** "
            f"| {s['AP50']:.2f} | {s['mAP_heldout']:.2f} | {f'{c:.2f}' if c else ''} "
            f"| [`{a['expect']}`](../../results/metrics/{a['expect']}) |"
        )
    del expand
    return "\n".join(lines)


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
    spec = yaml.safe_load((ROOT / "results" / "leaderboard.yaml").read_text())
    board = ROOT / "results" / "leaderboard.md"
    board.write_text(
        "# Leaderboard\n\n"
        "Generated by `scripts/make_leaderboard.py` from `results/leaderboard.yaml`, "
        "`results/metrics/` and `results/runs/`; never edit by hand. The full story, with images, "
        "is [REPORT_FULL.ipynb](REPORT_FULL.ipynb).\n\n"
        "## Task 2: detection on RF100-VL\n\n"
        + rf100vl_sections(spec)
        + '\n## Task 1: classification with a "none" answer (ELEVATER open-set subset, dev)\n\n'
        + tables(runs)
        + "\n",
        encoding="utf-8",
    )
    index = ["| Pipeline | Task | Setting | What | Best result |", "|---|---|---|---|---|"]
    for folder in sorted((ROOT / "pipelines").glob("[!_]*/")):
        pid = folder.name
        if (folder / "variants.yaml").exists():
            rows = [(metrics(f)["mAP"], n) for n, sp, ev, f in fusion_rows(folder) if ev == "test"]
            settings = sorted({sp["setting"] for _, sp, _, _ in fusion_rows(folder)})
            best = max(rows)
            index.append(
                f"| [`{pid}`]({pid}/) | detection | {', '.join(settings)} "
                f"| sources (SAM 3, MM-GDINO, MLLMs) → WBF → optional judge; {len(rows)} variants "
                f"on the full test | {best[0]:.2f} mAP (`{best[1]}`, full test) |"
            )
            replace_block(folder / "README.md", "results", fusion_results(folder))
        elif (folder / "recipe.yaml").exists():
            r = yaml.safe_load((folder / "recipe.yaml").read_text())
            evs = [
                s["evaluate"]
                for s in r.get("steps", [])
                if "evaluate" in s and s["evaluate"].get("expect")
            ]
            full = [metrics(e["expect"])["mAP"] for e in evs if not e.get("images")]
            mini = [(metrics(e["expect"])["mAP"], e["images"]) for e in evs if e.get("images")]
            best = (
                f"{max(full):.2f} mAP (full test)"
                if full
                else (f"{max(mini)[0]:.2f} mAP (mini-test {max(mini)[1]})" if mini else "")
            )
            index.append(
                f"| [`{pid}`]({pid}/) | detection | {r['setting']} "
                f"| {r['title'].strip(chr(34))} | {best} |"
            )
            replace_block(folder / "README.md", "results", recipe_results(pid))
        elif (folder / "pipeline.py").exists():
            mine = [(m, d) for d, m in runs if m["pipeline"] == pid]
            if mine:
                metric_name, key = COLUMNS[task_of(mine[0][0])][0]
                v = max(m["mean"][key] for m, _ in mine)
                best = f"{pct(v)} {metric_name} ({mine[0][0]['subset']})"
            else:
                best = ""
            index.append(
                f"| [`{pid}`]({pid}/) | {task_of(mine[0][0]) if mine else ''} | | | {best} |"
            )
            replace_block(folder / "README.md", "results", tables(runs, pid))
    replace_block(ROOT / "pipelines" / "README.md", "pipelines-index", "\n".join(index))
    print(
        f"{len(runs)} run(s), {len(spec['sections'])} RF100-VL section(s) "
        f"-> {board.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

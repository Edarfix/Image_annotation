"""Regenerate the leaderboard from the results JSONs (never edit it by hand).

Usage::

    uv run python scripts/make_leaderboard.py

Writes:

- ``results/leaderboard.md``: published numbers and our pipelines (full test and mini-tests),
  built from ``results/leaderboard.yaml`` and the results JSONs of ``results/metrics/``;
- the index section of ``configs/pipelines/README.md`` (one line per pipeline: best mAP);
- the results block of each pipeline README: the fusion variants of ``variants.yaml``, or the
  ``evaluate`` steps of a recipe pipeline's ``recipe.yaml``.

Settings and subsets are never mixed in one table (README, "Reading the leaderboard").
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run as a script, the package may not be installed

from ovannot.utils.io import read_json  # noqa: E402

METRICS = ROOT / "results" / "metrics"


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


def link(pid: str, prefix: str = "../configs/pipelines/") -> str:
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
            f"| [`{f}`](../../../results/metrics/{f}) |"
        )
    return "\n".join(lines)


def variant_settings() -> dict[str, str]:
    """``p10_fusion:<variant>`` -> setting, over current and archived variants (``load_variants``),
    so that leaderboard rows naming an archived variant are still checked."""
    from ovannot.rf100vl.recipe import load_variants

    v = load_variants(ROOT / "configs" / "pipelines" / "p10_fusion")
    return {f"p10_fusion:{k}": sp["setting"] for k, sp in v.items() if sp.get("setting")}


def rf100vl_sections(spec: dict) -> str:
    """One ``###`` block per section (one evaluation set) of ``results/leaderboard.yaml``, then one
    table per setting inside it (in the order of ``spec["settings"]``): settings and evaluation
    sets are never mixed in one table. Published numbers are ranked with their setting."""
    cost = gpu_cost()
    known = variant_settings()
    settings = spec["settings"]
    parts = []
    for sec in spec["sections"]:
        by_setting: dict[str, list] = {k: [] for k in settings}
        for e in sec.get("published", []):
            name = e["method"] + (f" ({e['note']})" if e.get("note") else "")
            by_setting[e["setting"]].append(
                (
                    e["mAP"],
                    f"| {{rank}} | {name} | published | {e['mAP']:.1f} | | | | {e['source']} |",
                )
            )
        for r in sec["rows"]:
            st = r.get("setting") or known.get(r["pipeline"])
            if st not in settings:
                raise SystemExit(f"leaderboard.yaml: row {r['result']}: unknown setting {st!r}")
            if r["pipeline"] in known and known[r["pipeline"]] != st:
                raise SystemExit(
                    f"leaderboard.yaml: row {r['result']}: setting {st} but variant "
                    f"{r['pipeline']} is {known[r['pipeline']]}"
                )
            s = metrics(r["result"])
            c = cost.get(r["result"])
            by_setting[st].append(
                (
                    s["mAP"],
                    f"| {{rank}} | **Ours:** {r['method']} | {link(r['pipeline'])} "
                    f"| **{s['mAP']:.2f}** "
                    f"| {s['AP50']:.2f} | {s['n_datasets']} | {f'{c:.2f}' if c else ''} "
                    f"| [`{r['result']}`](metrics/{r['result']}) |",
                )
            )
        head = (
            "| Rank | Method | Pipeline | mAP | AP50 | Datasets | GPU-s/img | Source |\n"
            "|---:|---|---|---:|---:|---:|---:|---|"
        )
        block = [f"### {sec['title']}\n\n{sec['about']}\n"]
        for st, entries in by_setting.items():
            if not entries:
                continue
            entries.sort(key=lambda x: -x[0])
            lines = [line.format(rank=i) for i, (_, line) in enumerate(entries, 1)]
            block.append(
                f"#### Setting `{st}`\n\n_{settings[st]}_\n\n" + "\n".join([head, *lines]) + "\n"
            )
        parts.append("\n".join(block))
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
            f"| [`{a['expect']}`](../../../results/metrics/{a['expect']}) |"
        )
    del expand
    return "\n".join(lines)


def replace_block(path: Path, name: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- BEGIN {name}[^\n]*-->\n).*?(<!-- END {name} -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"{path}: no '{name}' block")
    path.write_text(pattern.sub(lambda mt: mt.group(1) + body + "\n" + mt.group(2), text))


def main() -> int:
    spec = yaml.safe_load((ROOT / "results" / "leaderboard.yaml").read_text())
    board = ROOT / "results" / "leaderboard.md"
    board.write_text(
        "# Leaderboard\n\n"
        "Generated by `scripts/make_leaderboard.py` from `results/leaderboard.yaml` and "
        "`results/metrics/`; never edit by hand. The full story, with images, "
        "is [REPORT_FULL.ipynb](REPORT_FULL.ipynb).\n\n"
        "## Detection on RF100-VL\n\n" + rf100vl_sections(spec),
        encoding="utf-8",
    )
    index = ["| Pipeline | Task | Setting | What | Best result |", "|---|---|---|---|---|"]
    for folder in sorted((ROOT / "configs" / "pipelines").glob("[!_]*/")):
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
    replace_block(ROOT / "configs" / "pipelines" / "README.md", "pipelines-index", "\n".join(index))
    print(f"{len(spec['sections'])} RF100-VL section(s) -> {board.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

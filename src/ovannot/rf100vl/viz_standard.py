"""Tables and figures of the standard-pipeline section of REPORT_FULL (``scripts/report_sections/
standard.py``): box sources, settings, ablations, chosen pipelines, cost against mAP.

Everything is read from ``configs/pipelines/p10_fusion/{sources,variants,variants_archive,ablations}.yaml``,
``results/metrics/`` (results JSONs, ``ablation/``, ``efficiency.json``); no model call, no new
number. Image panels reuse ``viz.compare`` (labels added to ``viz.PIPES`` at import time).
"""

from __future__ import annotations

import json
from functools import lru_cache

import matplotlib.pyplot as plt
import yaml

from ovannot.rf100vl import viz
from ovannot.rf100vl.recipe import load_variants

ROOT = viz.ROOT
RES = viz.RES
P10 = ROOT / "configs/pipelines/p10_fusion"
ABL = RES / "ablation"
DOMAINS = viz.DOMAIN_ORDER

# Settings (owner's decision of 2026-12-02, logs/question.txt Q8 a).
ZS, ZSL = "zero_shot", "zero_shot_llm_names"
SETTING_TEXT = {
    ZS: "image + verbatim class names",
    ZSL: "image + class names + phrases an LLM wrote from the names alone",
    "few_shot": "+ the official 10-shot split",
    "few_shot_llm_names": "10-shot + LLM-rewritten names",
    "distilled": "zero-shot + unlabelled train images",
    "distilled_llm_names": "distilled, teacher with LLM-rewritten names",
}

# Categorical slots 1-3 of the reference palette (same order as viz.IOU_COLORS).
C_DET, C_MLLM, C_FUSION = "#257de0", "#f47230", "#00b894"
C_DEV, C_TEST = "#257de0", "#f47230"

# Panel labels of the new caches (viz.compare / viz.panel read viz.PIPES).
NEW_PIPES = {
    "YOLOE": "proposals/yoloe_11l",
    "zs best": "fused/zs_best",
    "zs efficient": "fused/zs_eff",
    "llm-names best": "A/five_q122_4way_tight",
    "llm-names efficient": "fused/zsl_eff",
}
viz.PIPES.update(NEW_PIPES)


@lru_cache(maxsize=1)
def sources() -> dict:
    return yaml.safe_load((P10 / "sources.yaml").read_text())["sources"]


@lru_cache(maxsize=1)
def variants() -> dict:
    return load_variants(P10)


@lru_cache(maxsize=1)
def components_cost() -> dict:
    """GPU-s per image of the components measured by ``analysis.efficiency`` (tightening,
    judge)."""
    f = RES / "efficiency.json"
    comps = json.loads(f.read_text())["components"] if f.exists() else {}
    return {k: v.get("gpu_s_per_image") for k, v in comps.items()}


def _res(rel: str | None) -> dict | None:
    if not rel or not (RES / rel).exists():
        return None
    return json.loads((RES / rel).read_text())


def leaves(name: str) -> tuple[set[str], set[str], bool]:
    """(sources, tightened sources, judged) of a variant or source, recursively."""
    if name.partition("@")[0] in sources():
        base, _, mod = name.partition("@")
        return {base}, ({base} if mod == "tight" else set()), False
    v = variants()[name]
    src, tight, judged = set(), set(), bool(v.get("judge"))
    for k in v["src"]:
        s, t, j = leaves(k)
        src |= s
        tight |= t
        judged |= j
    return src, tight, judged


def setting(name: str) -> str:
    """Setting of a variant from what its sources were prompted with (logs/question.txt Q8 a): a
    source or judge using LLM-rewritten names makes it ``*_llm_names``."""
    src, _, judged = leaves(name)
    base = (variants().get(name) or {}).get("setting", "zero_shot")
    if base == "zero_shot" and any(sources()[s]["setting"] != "zero_shot" for s in src):
        base = next(sources()[s]["setting"] for s in src if sources()[s]["setting"] != "zero_shot")
    llm = judged or any(str(sources()[s]["names"]).startswith("llm") for s in src)
    return f"{base}_llm_names" if llm and not base.endswith("_llm_names") else base


def cost(name: str) -> tuple[float | None, float]:
    """(B200 GPU-s per image, API $ per image) of a variant: sum over its sources, + SAM 3
    tightening per tightened source, + the judge (Qwen3.5-122B crop verifier). None when a GPU
    cost is not measured."""
    src, tight, judged = leaves(name)
    comp = components_cost()
    gpu, usd = 0.0, 0.0
    for s in src:
        c = sources()[s].get("cost", {})
        if "gpu_s_per_image" in c:
            gpu += float(c["gpu_s_per_image"])
        elif "api_usd_per_image" in c:
            usd += float(c["api_usd_per_image"])
        else:
            return None, usd
    gpu += len(tight) * (comp.get("tight_sam3") or 0.0)
    if judged:
        if not comp.get("ver_q122"):
            return None, usd
        gpu += comp["ver_q122"]
    return gpu, usd


def _cost_txt(name: str) -> str:
    g, u = cost(name)
    if g is None:
        src, _, _ = leaves(name)
        if any("subscription" in sources()[s].get("cost", {}) for s in src):
            return "subscription"
        return "not measured"
    if u and not g:
        return f"${u:.4f} API"
    return f"{g:.2f} GPU-s" + (f" + ${u:.4f} API" if u else "")


def _fmt(x: float | None, bold: bool = False) -> str:
    if x is None:
        return "-"
    return f"**{x:.2f}**" if bold else f"{x:.2f}"


def summary(name: str, evalset: str) -> dict | None:
    r = _res((variants().get(name) or {}).get("eval", {}).get(evalset))
    return r["summary"] if r else None


def sources_overview(keys: list[str] | None = None) -> None:
    """One row per source: model, family, setting, prompted with, cost, dev and full-test mAP
    alone (the variant of the same name)."""
    keys = keys or [k for k, v in sources().items() if v["family"] != "finetuned"]
    lines = [
        "| Source | Model | Family | Setting | Prompted with | Cost per image | Dev mAP "
        "| Full test mAP | Held-out mAP |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for k in keys:
        s = sources()[k]
        dev, test = summary(k, "valid"), summary(k, "test")
        mt5 = summary(k, "mt5")
        test_txt = _fmt(test["mAP"], True) if test else (f"mt5 {mt5['mAP']:.2f}" if mt5 else "-")
        lines.append(
            f"| `{k}` | {s['model'].split('(')[0].strip()} | {s['family']} | {setting(k)} "
            f"| {s['names']} | {_cost_txt(k)} | {_fmt(dev and dev['mAP'])} | {test_txt} "
            f"| {_fmt(test and test['mAP_heldout'])} |"
        )
    viz.md(
        "\n".join(lines) + "\n\nCost: B200 GPU-seconds per image (batch 1, inference only), or "
        "API list price. Dev = `valid` of the 5 dev datasets (472 images, sparse labels); held-out "
        "= the 95 test datasets not used for tuning. Source: `sources.yaml`, `variants*.yaml`, "
        "`results/metrics/`."
    )


def source_card(key: str) -> None:
    """What the source is, how it is called (``how`` and the exact ``call``), its cost, and its
    scores alone (dev, full test, mt5)."""
    s = sources()[key]
    rows = []
    for ev, lab in (("valid", "dev"), ("test", "full test"), ("mt5", "mini-test mt5")):
        x = summary(key, ev)
        if x:
            f = variants()[key]["eval"][ev]
            rows.append(f"{lab} **{x['mAP']:.2f}** (AP50 {x['AP50']:.2f}, `{f}`)")
    tv = f"{key}_tight"
    if tv in variants():
        for ev, lab in (("valid", "dev"), ("test", "full test")):
            x = summary(tv, ev)
            if x:
                rows.append(f"tightened by SAM 3, {lab} **{x['mAP']:.2f}**")
    viz.md(
        f"**`{key}`**: {s['model']}. Setting `{setting(key)}` ({s['names']}). "
        f"Cost per image: {_cost_txt(key)}.\n\n"
        f"{s.get('how', '').strip()}\n\n"
        f"Alone: {'; '.join(rows) if rows else 'no stored result'}.\n\n"
        f"```bash\n{s.get('call', '(see configs/pipelines/p20_finetune)').strip()}\n```"
    )


def variants_table(names: list[str], evalsets: tuple[str, ...] = ("valid", "test")) -> None:
    """Variants (current and archived) with setting, sources, cost, and mAP per evaluation set
    (held-out = test without the 5 dev datasets)."""
    head = ["Variant", "Setting", "Sources (weight)", "GPU-s/img (+ API)"]
    for ev in evalsets:
        head += {"valid": ["dev mAP"], "test": ["test mAP", "held-out"], "mt5": ["mt5 mAP"]}[ev]
    lines = ["| " + " | ".join(head) + " |", "|---|---|---|---|" + "---:|" * (len(head) - 4)]
    for n in names:
        v = variants()[n]
        src = ", ".join(f"{k}:{w:g}" for k, w in v["src"].items()) + (
            " → judge" if v.get("judge") else ""
        )
        cells = [f"`{n}`", setting(n), src, _cost_txt(n)]
        for ev in evalsets:
            x = summary(n, ev)
            cells.append(_fmt(x and x["mAP"], ev == "test"))
            if ev == "test":
                cells.append(_fmt(x and x["mAP_heldout"]))
        lines.append("| " + " | ".join(cells) + " |")
    viz.md("\n".join(lines))


def _study(name: str, split: str) -> dict | None:
    f = ABL / f"{name}_{'dev_valid' if split == 'valid' else 'all_test'}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _comp_label(c: str) -> str:
    return {"tight": "SAM 3 tightening", "judge": "judge (crop verifier)"}.get(c, f"`{c}`")


def ablation_table(name: str) -> None:
    """Leave-one-out from the full configuration: mAP lost when each component is removed, on
    dev and on the held-out test datasets (ablation/<study>_*.json)."""
    dev, test = _study(name, "valid"), _study(name, "test")
    if dev is None:
        viz.md(f"(ablation `{name}` not run)")
        return
    fd = dev["full"]["summary"]
    ft = test["full"]["summary"] if test else None
    lines = [
        "| Removed | dev mAP | Δ dev | dev AP50 | held-out test mAP | Δ test |",
        "|---|---:|---:|---:|---:|---:|",
        f"| nothing (full) | {fd['mAP']:.2f} | | {fd['AP50']:.2f} | "
        f"{_fmt(ft and ft['mAP_heldout'])} | |",
    ]
    for c, d in sorted(dev["loo_full"].items(), key=lambda x: -x[1]):
        sd = dev["loo_rows"][c]["summary"]
        st = test["loo_rows"][c]["summary"] if test else None
        dt = test["loo_full_heldout"][c] if test else None
        lines.append(
            f"| {_comp_label(c)} | {sd['mAP']:.2f} | {d:+.2f} | {sd['AP50']:.2f} "
            f"| {_fmt(st and st['mAP_heldout'])} | {'-' if dt is None else f'{dt:+.2f}'} |"
        )
    viz.md(
        "\n".join(lines) + "\n\nΔ = mAP of the full configuration minus mAP without the "
        "component (positive: the component helps). Test = the 95 held-out datasets. Source: "
        f"`metrics/ablation/{name}_dev_valid.json`"
        + (f", `{name}_all_test.json`." if test else ".")
    )


def elimination(name: str) -> None:
    """Backward elimination on dev, then the one-shot test confirmation and the final choice."""
    dev, test = _study(name, "valid"), _study(name, "test")
    if dev is None:
        return
    lines = ["| Round | dev mAP | Components | Removed next (Δ dev) |", "|---|---:|---|---|"]
    rounds = dev["elimination"]
    for i, r in enumerate(rounds):
        nxt = ""
        if r["delta"]:
            c = min(r["delta"], key=r["delta"].get)
            if r["delta"][c] <= 0:
                nxt = f"{_comp_label(c)} ({r['delta'][c]:+.2f})"
        lines.append(f"| {i} | {r['mAP']:.2f} | {', '.join(r['components'])} | {nxt or 'stop'} |")
    out = "\n".join(lines)
    if test:
        conf = ", ".join(
            f"{_comp_label(c)} {v:+.2f}"
            for c, v in sorted(test["confirm_delta_heldout"].items(), key=lambda x: -x[1])
        )
        f, fd = test["final"]["summary"], test["final_dev"]["summary"]
        out += (
            f"\n\n**Test confirmation** (held-out Δ of each component of the dev selection; kept "
            f"if ≥ {test['min_gain']}): {conf}. Dropped: "
            f"{', '.join(_comp_label(c) for c in test['dropped']) or 'none'}. **Final**: "
            f"{', '.join(test['final']['components'])}: dev {fd['mAP']:.2f}, full test "
            f"**{f['mAP']:.2f}** (held-out {f['mAP_heldout']:.2f}, AP50 {f['AP50']:.2f})."
        )
    viz.md(out)


def ablation_bars(name: str, title: str = "") -> None:
    """Δ mAP per removed component, dev and held-out test side by side (horizontal bars)."""
    dev, test = _study(name, "valid"), _study(name, "test")
    if dev is None:
        return
    comps = sorted(dev["loo_full"], key=lambda c: dev["loo_full"][c])
    y = range(len(comps))
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(comps) + 1.0))
    h = 0.38
    ax.barh([i + h / 2 for i in y], [dev["loo_full"][c] for c in comps], h, color=C_DEV,
            label="dev (472 images)")  # fmt: skip
    if test:
        ax.barh([i - h / 2 for i in y], [test["loo_full_heldout"][c] for c in comps], h,
                color=C_TEST, label="full test, 95 held-out datasets")  # fmt: skip
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels([_comp_label(c).strip("`") for c in comps], fontsize=8)
    ax.set_xlabel("mAP lost when the component is removed")
    ax.grid(axis="x", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(title or name, fontsize=9)
    fig.tight_layout()
    plt.show()


def efficient_grid(name: str, k: int = 8) -> None:
    """The k best subsets of cheap sources under the cost cap, on dev, and the test run of the
    selected one."""
    dev, test = _study(name, "valid"), _study(name, "test")
    if dev is None:
        viz.md(f"(efficient search `{name}` not run)")
        return
    lines = ["| Sources | GPU-s/img | dev mAP | dev AP50 |", "|---|---:|---:|---:|"]
    for r in dev["grid"][:k]:
        lines.append(f"| {', '.join(r['components'])} | {r['gpu_s_per_image']:.2f} "
                     f"| {r['mAP']:.2f} | {r['AP50']:.2f} |")  # fmt: skip
    out = "\n".join(lines) + f"\n\n{len(dev['grid'])} subsets with cost ≤ {dev['max_gpu_s']} GPU-s."
    if test:
        f = test["final"]["summary"]
        out += (f" Selected: {', '.join(test['selected_dev'])}: full test **{f['mAP']:.2f}** "
                f"(held-out {f['mAP_heldout']:.2f}).")  # fmt: skip
    viz.md(out)


def cost_plot(points: list[tuple[str, str, str]], title: str = "") -> None:
    """Full-test mAP against B200 GPU-s per image (log scale). ``points`` = (label, variant,
    kind) with kind detector | mllm | fusion; API-priced variants are drawn at their GPU cost
    with an open marker."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    col = {"detector": C_DET, "mllm": C_MLLM, "fusion": C_FUSION}
    seen = set()
    for label, v, kind in points:
        s = summary(v, "test")
        g, u = cost(v)
        if s is None or g is None:
            continue
        g = max(g, 0.01)
        open_ = u > 0
        ax.scatter([g], [s["mAP"]], s=46, zorder=3, edgecolor=col[kind], linewidth=1.6,
                   facecolor="white" if open_ else col[kind],
                   label=None if kind in seen else kind)  # fmt: skip
        seen.add(kind)
        ax.annotate(label, (g, s["mAP"]), xytext=(5, 3), textcoords="offset points", fontsize=7,
                    color="#191919")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("B200 GPU-seconds per image (log); open marker = also paid API calls")
    ax.set_ylabel("full test mAP")
    ax.grid(color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    plt.show()

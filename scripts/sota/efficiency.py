"""Efficiency of the RF100-VL zero-shot pipelines: GPU-seconds per image (B200) against mAP (CPU).

Component costs, measured from job logs (no new GPU run):
- detectors (``propose.py``): sum of the per-dataset inference times it prints for the test split
  (``logs/sota/sota-propose_<job>.log``; batch 1, one B200, model load excluded), divided by the
  number of images. The proposal tag (``mx`` = expanded names) comes from the job's sbatch line.
- vLLM components (MLLM-alone boxes, crop verifiers), from the given job ids:
  ``active``  = engine-busy time (10-s vLLM stat lines with running requests or non-zero
  throughput, over every attempt's log) x GPUs of the job, per image processed;
  ``all_in``  = SLURM elapsed x GPUs (server starts, restarts, idle tails included), per image.
  Verifiers are also given per crop; their per-image cost is per-crop cost x mean number of
  verified crops per test image (from the verify cache).
Pipeline cost = sum of its components (fusion / rescoring run on CPU and are not counted; the
name expansion is one text call per dataset, not per image).

Usage: python scripts/sota/efficiency.py [--vllm NAME=JOB[,JOB...]] ... [--plot PNG]
Writes research/rf100vl_sota/results/efficiency.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs/sota"
RES = ROOT / "research/rf100vl_sota/results"
CACHE = ROOT / "cache/sota"
N_TEST = 14446

# pipeline id -> (components, result stems in preference order: full test first, then dev)
PIPELINES = {
    "sam3": (["sam3"], ["zs_sam3_all_test", "zs_sam3_dev_valid"]),
    "mmgdino_b": (["mmgdino_b"], ["zs_mmgdino_b_all_test", "zs_mmgdino_b_dev_valid"]),
    "mmgdino_l": (["mmgdino_l"], ["zs_mmgdino_l_all_test", "zs_mmgdino_l_dev_valid"]),
    "sam3_mx": (["sam3_mx"], ["zs_sam3_mx_all_test", "zs_sam3_mx_dev_valid"]),
    "eff3": (["sam3", "sam3_mx", "mmgdino_b"], ["zs_eff3_all_test", "zs_eff3_dev_valid"]),
    "five": (
        ["sam3", "mmgdino_l", "mmgdino_b", "sam3_mx", "mmgdino_l_mx"],
        ["zs_five_all_test", "fz_five_dev_valid"],
    ),
    "mllm_q9": (["mllm_q9"], ["zs_mllm_q9_all_test", "B_mllm_q9_dev_valid"]),
    "mllm_q122": (["mllm_q122"], ["zs_mllm_q122_all_test", "B_mllm_q122_dev_valid"]),
    "eff3_mllm9": (
        ["sam3", "sam3_mx", "mmgdino_b", "mllm_q9"],
        ["zs_eff3_mllmq9_all_test", "A_eff3_plus_q9_w5_dev_valid"],
    ),
    "five_mllm122": (
        ["sam3", "mmgdino_l", "mmgdino_b", "sam3_mx", "mmgdino_l_mx", "mllm_q122"],
        ["zs_five_mllmq122_all_test", "B_five_plus_q122_dev_valid"],
    ),
    "eff3_ver9": (
        ["sam3", "sam3_mx", "mmgdino_b", "ver_q9"],
        ["zs_eff_q9_all_test", "zs_eff_q9_dev_valid"],
    ),
    "five_ver122": (
        ["sam3", "mmgdino_l", "mmgdino_b", "sam3_mx", "mmgdino_l_mx", "ver_q122"],
        ["zs_top_q122_all_test", "zs_top_q122_dev_valid"],
    ),
    "five_ver122_mllm122": (
        ["sam3", "mmgdino_l", "mmgdino_b", "sam3_mx", "mmgdino_l_mx", "ver_q122", "mllm_q122"],
        ["zs_top_q122_mllm_q122_all_test", "B_top_plus_q122_dev_valid"],
    ),
    # same architecture and inference code as MM-GDINO-B (finetune_gdino.infer uses
    # propose.MMGDinoProposer): inference cost = mmgdino_b; training cost reported apart
    "distill_student": (
        ["mmgdino_b"],
        ["zs_distill5q_t0.3_all_test", "distill_b_t0.25_dev_valid"],
    ),
    # 2026-11-21 (A): SAM 3 box tightening + SAM-IoU rescoring of the MLLM boxes (T-mllm)
    "mllm_q122_tight": (["mllm_q122", "tight_sam3"], ["A/A_tight_mllm_q122_all_test"]),
}
# GPU part only: pipelines with API MLLM sources (e.g. five + q122 + ML4 v2 + GLM v2) not listed.
VERIFY_CACHE = {"ver_q9": "q9_eff3_desc", "ver_q122": "q122_five_desc"}


def sacct(job: str, fields: str) -> str:
    r = subprocess.run(
        ["sacct", "-j", job, "-X", "-n", "-P", "-o", fields], capture_output=True, text=True
    )
    return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""


def detector_costs() -> dict:
    agg: dict[str, list] = {}
    for f in sorted(LOGS.glob("sota-propose_*.log")) + sorted(LOGS.glob("rfvl_*tprop*_*.log")):
        job = f.stem.rsplit("_", 1)[-1]
        tag = re.search(r"--tag (\S+)", sacct(job, "SubmitLine"))
        tag = tag.group(1) if tag else ""
        text = f.read_text(errors="ignore")
        pat = r"^(\S+) (\S+) test: (\d+) images, \d+ classes, (\d+)s"
        for m in re.finditer(pat, text, re.M):
            name = m.group(1) + (f"_{tag}" if tag else "")
            a = agg.setdefault(name, [0, 0.0, set()])
            if m.group(2) in a[2]:
                continue  # a dataset re-run after a failure: count it once
            a[2].add(m.group(2))
            a[0] += int(m.group(3))
            a[1] += float(m.group(4))
    return {
        k: {
            "gpu_s_per_image": s / n,
            "images": n,
            "datasets": len(d),
            "how": "propose.py per-dataset inference time, 1 B200, batch 1",
        }
        for k, (n, s, d) in agg.items()
        if n
    }


def tighten_cost() -> dict:
    """SAM 3 tightening (tighten.py): per-dataset time on the test split, model load excluded."""
    n = sec = 0.0
    for f in sorted(LOGS.glob("rfvl_A_tight_t[0-9]*.log")):  # full-test inputs only
        for m in re.finditer(
            r"^tightened \S+ test: (\d+) images, \d+ boxes, ([\d.]+)s",
            f.read_text(errors="ignore"),
            re.M,
        ):
            n += int(m.group(1))
            sec += float(m.group(2))
    if not n:
        return {}
    return {
        "tight_sam3": {
            "gpu_s_per_image": sec / n,
            "images": int(n),
            "how": "tighten.py per-dataset time (top-150 boxes, incl. image encoder), 1 B200",
        }
    }


def active_seconds(job: str) -> float:
    busy = 0
    for log in (LOGS / job).glob("vllm_*.log"):
        for line in log.read_text(errors="ignore").splitlines():
            m = re.search(
                r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) "
                r"tokens/s, Running: (\d+)",
                line,
            )
            if m and (float(m.group(1)) > 0 or float(m.group(2)) > 0 or int(m.group(3)) > 0):
                busy += 1
    return 10.0 * busy


def vllm_cost(name: str, jobs: list[str]) -> dict:
    act = alli = 0.0
    images = 0
    datasets = set()
    for job in jobs:
        line = sacct(job, "Elapsed,AllocTRES")
        el, tres = line.split("|")
        h, m, s = el.split("-")[-1].split(":")
        days = int(el.split("-")[0]) if "-" in el else 0
        sec = days * 86400 + int(h) * 3600 + int(m) * 60 + int(s)
        g = re.search(r"gres/gpu=(\d+)", tres)
        gpus = int(g.group(1)) if g else 1
        act += active_seconds(job) * gpus
        alli += sec * gpus
        log = next(LOGS.glob(f"*_{job}.log"))
        text = log.read_text(errors="ignore")
        pat = r"^(?:verified (\S+) test: (\d+) images|\S+ (\S+): (\d+) images, \d+ boxes)"
        for m in re.finditer(pat, text, re.M):
            ds, n = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            if ds not in datasets:
                datasets.add(ds)
                images += int(n)
    out = {"jobs": jobs, "images": images, "datasets": len(datasets)}
    out["active_gpu_s_per_image"] = act / max(images, 1)
    out["all_in_gpu_s_per_image"] = alli / max(images, 1)
    if name in VERIFY_CACHE:
        vdir = CACHE / "verify" / VERIFY_CACHE[name]
        crops_job = sum(
            len(json.loads(x)["p_yes"])
            for d in datasets
            for x in (vdir / d / "test.jsonl").read_text().splitlines()
        )
        crops_all = sum(
            len(json.loads(x)["p_yes"])
            for f in vdir.glob("*/test.jsonl")
            for x in f.read_text().splitlines()
        )
        per_img = crops_all / N_TEST
        out.update(
            crops=crops_job,
            active_gpu_s_per_crop=act / max(crops_job, 1),
            all_in_gpu_s_per_crop=alli / max(crops_job, 1),
            mean_crops_per_test_image=per_img,
        )
        out["active_gpu_s_per_image"] = out["active_gpu_s_per_crop"] * per_img
        out["all_in_gpu_s_per_image"] = out["all_in_gpu_s_per_crop"] * per_img
    out["gpu_s_per_image"] = out["active_gpu_s_per_image"]
    return out


def score(stems: list[str]) -> tuple[float | None, str | None]:
    for s in stems:
        f = RES / f"{s}.json"
        if f.exists():
            return json.loads(f.read_text())["summary"]["mAP"], s
    return None, None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vllm", action="append", default=[], help="NAME=JOB[,JOB...]")
    p.add_argument("--plot", type=Path, default=None)
    args = p.parse_args()
    comp = detector_costs()
    comp.update(tighten_cost())
    for spec in args.vllm:
        name, jobs = spec.split("=")
        comp[name] = vllm_cost(name, jobs.split(","))
    rows = []
    for pid, (parts, stems) in PIPELINES.items():
        missing = [c for c in parts if c not in comp]
        cost = None if missing else sum(comp[c]["gpu_s_per_image"] for c in parts)
        m, stem = score(stems)
        rows.append(
            {
                "pipeline": pid,
                "components": parts,
                "gpu_s_per_image": cost,
                "missing_costs": missing,
                "mAP": m,
                "eval": None if stem is None else ("test" if "all_test" in stem else "dev"),
                "results": stem,
            }
        )
    out = {"components": comp, "pipelines": rows}
    (RES / "efficiency.json").write_text(json.dumps(out, indent=1, default=list))
    print(f"{'component':<16} GPU-s/img  (images)")
    for k, v in sorted(comp.items()):
        extra = (
            f" all-in {v['all_in_gpu_s_per_image']:.3f}" if "all_in_gpu_s_per_image" in v else ""
        )
        print(f"{k:<16} {v['gpu_s_per_image']:.3f}  ({v['images']}){extra}")
    print(f"\n{'pipeline':<22} {'GPU-s/img':>9} {'mAP':>6} eval  mAP/GPU-s")
    for r in rows:
        c, m = r["gpu_s_per_image"], r["mAP"]
        print(
            f"{r['pipeline']:<22} {c if c is None else round(c, 3)!s:>9} "
            f"{m if m is None else round(m, 2)!s:>6} {r['eval']!s:<5} "
            f"{'' if c is None or m is None else round(m / c, 1)}"
        )
    if args.plot:
        plot(rows, args.plot)


def plot(rows: list[dict], dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    pts = [r for r in rows if r["gpu_s_per_image"] and r["mAP"] is not None]
    for ev, color, marker in (("test", "#2a78d6", "o"), ("dev", "#eb6834", "s")):
        sel = [r for r in pts if r["eval"] == ev]
        ax.scatter(
            [r["gpu_s_per_image"] for r in sel],
            [r["mAP"] for r in sel],
            c=color,
            marker=marker,
            s=36,
            label=f"{ev} mAP"
            + (
                " (full test, 100 datasets)"
                if ev == "test"
                else " (5 dev datasets, not comparable)"
            ),
            zorder=3,
        )
        for r in sel:
            ax.annotate(
                r["pipeline"],
                (r["gpu_s_per_image"], r["mAP"]),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=7,
                color="#52514e",
            )
    test = sorted((r for r in pts if r["eval"] == "test"), key=lambda r: r["gpu_s_per_image"])
    front, best = [], -1.0
    for r in test:
        if r["mAP"] > best:
            front.append(r)
            best = r["mAP"]
    ax.plot(
        [r["gpu_s_per_image"] for r in front],
        [r["mAP"] for r in front],
        color="#2a78d6",
        lw=1,
        alpha=0.6,
        zorder=2,
        label="Pareto front (test)",
    )
    ax.axvline(0.2, color="#999999", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("GPU-seconds per image (B200, engine-active time; log scale)")
    ax.set_ylabel("mAP (RF100-VL, zero-shot)")
    ax.set_title("RF100-VL zero-shot pipelines: accuracy vs GPU cost")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    print("plot:", dest)


if __name__ == "__main__":
    main()

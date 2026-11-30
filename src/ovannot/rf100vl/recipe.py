"""Run the CPU part of an RF100-VL pipeline from its recipe (``pipelines/<id>/recipe.yaml``).

A pipeline is a chain of steps over the prediction cache (``common.py``). The model steps
(detectors, MLLMs, verifier, SAM 3 tightening, fine-tuning) run on GPUs or APIs and fill the
cache; the recipe lists them under ``model_steps`` as the commands that were used. Everything
after them is CPU work, done here:

- ``fuse``: weighted box fusion of cached sources (``fusion.py``);
- ``rescore``: verifier re-scoring (``rescore.py``);
- ``tighten``: SAM 3 box tightening applied to cached boxes (``tighten_apply.py``);
- ``evaluate``: official-protocol mAP (``evaluate.py``), compared with the stored result file
  named by ``expect`` (``results/metrics/<expect>``).

``include: [p12_zs_five]`` runs another recipe's steps first. Directories are relative to
``cache/rf100vl``. Steps whose output already exists are skipped unless ``--force``.

Usage (login node, CPU):
    python -m ovannot.rf100vl.recipe p14_zs_top --split test             # run, compare
    python -m ovannot.rf100vl.recipe p14_zs_top --work cache/rf100vl/check/p14 --check
``--work`` writes every step output under that directory and reads inputs from it first, so
the stored caches are never overwritten (how the refactored code was checked against the
stored numbers). ``--check`` exits non-zero when an ``expect`` differs by more than 1e-6 mAP.
``--write NAME`` stores the evaluation as ``results/metrics/<name>_<group>_<split>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from ovannot.rf100vl import common
from ovannot.rf100vl.evaluate import evaluate_dir, summarise
from ovannot.rf100vl.fusion import fuse_dirs
from ovannot.rf100vl.rescore import rescore_dirs
from ovannot.rf100vl.tighten_apply import load as load_tight
from ovannot.rf100vl.tighten_apply import tighten_dirs

PIPELINES = common.ROOT / "pipelines"
STEP_KINDS = ("fuse", "rescore", "tighten", "evaluate")


def load_recipe(name: str | Path) -> dict:
    """A recipe by pipeline id (``p12_zs_five``), folder or file."""
    p = Path(name)
    if not p.exists():
        p = PIPELINES / str(name)
    if p.is_dir():
        p = p / "recipe.yaml"
    recipe = yaml.safe_load(p.read_text())
    for step in recipe.get("steps", []):
        (kind,) = step
        if kind not in STEP_KINDS:
            raise ValueError(f"{p}: unknown step {kind!r} (expected one of {STEP_KINDS})")
    return recipe


def expand(recipe: dict, seen: set[str] | None = None) -> list[dict]:
    """The recipe's steps, after the steps of the recipes it includes (each included once)."""
    seen = set() if seen is None else seen
    steps = []
    for inc in recipe.get("include", []):
        if inc not in seen:
            seen.add(inc)
            steps += expand(load_recipe(inc), seen)
    return steps + list(recipe.get("steps", []))


class Runner:
    def __init__(
        self, split: str, group: str, work: Path | None, force: bool, jobs: int = 1
    ) -> None:
        self.split, self.group, self.work, self.force, self.jobs = split, group, work, force, jobs
        self.datasets = common.dataset_list(group)
        self.results: list[dict] = []

    def src(self, rel: str) -> Path:
        """An input directory: the work copy if the recipe made one, else the stored cache."""
        if self.work is not None and (self.work / rel).exists():
            return self.work / rel
        return common.cache_dir(rel)

    def dst(self, rel: str) -> Path:
        return (self.work / rel) if self.work is not None else common.cache_dir(rel)

    def done(self, out: Path) -> bool:
        return not self.force and all(
            (out / d / f"{self.split}.jsonl").exists() for d in self.datasets
        )

    def run(self, step: dict) -> None:
        ((kind, a),) = step.items()
        getattr(self, kind)(a)

    def fuse(self, a: dict) -> None:
        out = self.dst(a["out"])
        if self.done(out):
            print(f"fuse {a['out']}: exists, skipped")
            return
        srcs = [(self.src(s.rsplit(":", 1)[0]), float(s.rsplit(":", 1)[1])) for s in a["src"]]
        fuse_dirs(
            srcs, out, self.split, self.datasets, a.get("method", "wbf"), a["iou"], jobs=self.jobs
        )
        print(f"fuse {a['out']} <- {', '.join(a['src'])} (IoU {a['iou']})")

    def rescore(self, a: dict) -> None:
        out = self.dst(a["out"])
        if self.done(out):
            print(f"rescore {a['out']}: exists, skipped")
            return
        rescore_dirs(
            self.src(a["pred"]),
            self.src(a["verify"]),
            out,
            self.split,
            self.datasets,
            a["alpha"],
            a["p_rest"],
            a.get("combine", "geo"),
        )
        print(f"rescore {a['out']} <- {a['pred']} x {a['verify']}")

    def tighten(self, a: dict) -> None:
        out = self.dst(a["out"])
        if self.done(out):
            print(f"tighten {a['out']}: exists, skipped")
            return
        data = load_tight(self.src(a["pred"]), self.src(a["tight"]), self.datasets, self.split)
        tighten_dirs(
            data,
            out,
            self.split,
            a["lam"],
            a.get("gate_iou", 0.0),
            a.get("gate_sam", 0.0),
            a.get("beta", 0.0),
        )
        print(f"tighten {a['out']} <- {a['pred']} x {a['tight']}")

    def evaluate(self, a: dict) -> None:
        subset = None
        if a.get("images"):
            subset = json.loads((common.LISTS / f"{a['images']}_{self.split}.json").read_text())
        per = evaluate_dir(self.src(a["pred"]), self.split, self.datasets, subset, jobs=self.jobs)
        s = summarise(per)
        row = {"pred": a["pred"], "images": a.get("images"), "summary": s, "per_dataset": per}
        expect = a.get("expect")
        line = f"evaluate {a['pred']}{' on ' + a['images'] if a.get('images') else ''}: "
        line += f"mAP {s['mAP']:.2f} AP50 {s['AP50']:.2f} ({s['n_datasets']} datasets)"
        if expect and self.split in expect:  # stored results are per split
            ref = json.loads((common.METRICS / expect).read_text())["summary"]
            row["expect"], row["delta"] = expect, s["mAP"] - ref["mAP"]
            line += f" | stored {ref['mAP']:.2f} ({expect}), delta {row['delta']:+.2e}"
        print(line, flush=True)
        self.results.append(row)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pipeline", help="pipeline id (folder under pipelines/) or recipe path")
    p.add_argument("--split", default="test")
    p.add_argument("--group", default="all", help="all, dev, a,b,c or @file")
    p.add_argument("--work", type=Path, default=None, help="write outputs here, not the cache")
    p.add_argument("--force", action="store_true", help="redo steps whose output exists")
    p.add_argument("--check", action="store_true", help="fail if an expect differs")
    p.add_argument("--write", default=None, help="store the last evaluation under this name")
    p.add_argument("--jobs", type=int, default=8, help="datasets processed in parallel")
    args = p.parse_args(argv)
    work = args.work if args.work is None or args.work.is_absolute() else common.ROOT / args.work
    runner = Runner(args.split, args.group, work, args.force, args.jobs)
    for step in expand(load_recipe(args.pipeline)):
        runner.run(step)
    if args.write and runner.results:
        last = runner.results[-1]
        out = common.METRICS / f"{args.write}_{args.group}_{args.split}.json"
        out.write_text(
            json.dumps({"summary": last["summary"], "per_dataset": last["per_dataset"]}, indent=1)
        )
        print(f"wrote {out.relative_to(common.ROOT)}")
    bad = [r for r in runner.results if "delta" in r and abs(r["delta"]) > 1e-6]
    if args.check and bad:
        print(f"{len(bad)} evaluation(s) differ from the stored results", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

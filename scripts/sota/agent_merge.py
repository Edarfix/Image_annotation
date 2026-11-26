"""Variant C2 merge: the agent's reviewed detections + the prior fusion's (``five``) other boxes.

For each image: the agent's submission (its score for every box it kept, re-labelled or added)
plus the prior's boxes it did not keep:
- candidates it was shown (top-K by prior score) and left out: prior score x ``f_drop``;
- candidates beyond the top K (never shown): prior score x ``f_rest``.
A void or missing agent run falls back to the prior unchanged (counted). At most 500 boxes.
The factors are calibrated on dev only (``--grid``), then frozen for the test.

Usage:
  uv run python scripts/sota/agent_merge.py --run cache/sota/agent_c/<tag> --prior cache/sota/fused/five \
      --split valid --grid --images research/rf100vl_sota/agent_c/lists/dev_pilot.json
  uv run python scripts/sota/agent_merge.py --run ... --prior ... --split test --f-drop X --f-rest Y
      (writes cache/sota/agent_c/<tag>_m<X>_<Y>/<dataset>/<split>.jsonl for evaluate.py)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["image_id"]] = r
    return out


def merge_one(rec: dict | None, prior: dict, k: int, f_drop: float, f_rest: float) -> dict:
    empty = {"boxes": [], "scores": [], "labels": []}
    prior = prior or empty
    sub = rec.get("submission") if rec and rec.get("audit_ok") and rec.get("submitted") else None
    if sub is None:
        return {key: list(prior[key]) for key in ("boxes", "scores", "labels")}
    order = sorted(range(len(prior["scores"])), key=lambda i: -prior["scores"][i])
    used = {s for s in sub.get("src", []) if s and s.startswith("p")}
    dets = list(zip(sub["boxes"], sub["scores"], sub["labels"]))
    for rank, i in enumerate(order, 1):
        if rank <= k:
            if f"p{rank}" in used:
                continue
            f = f_drop
        else:
            f = f_rest
        if f > 0:
            dets.append((prior["boxes"][i], prior["scores"][i] * f, prior["labels"][i]))
    dets.sort(key=lambda d: -d[1])
    dets = dets[:500]
    return {
        "boxes": [d[0] for d in dets],
        "scores": [round(d[1], 6) for d in dets],
        "labels": [d[2] for d in dets],
    }


def merged(run: Path, prior_dir: Path, split: str, k: int, fd: float, fr: float) -> dict:
    recs = [json.loads(x) for x in (run / "records.jsonl").read_text().splitlines() if x]
    out: dict[str, dict[str, dict]] = {}
    priors: dict[str, dict] = {}
    for r in recs:
        ds = r["dataset"]
        if ds not in priors:
            priors[ds] = load_jsonl(prior_dir / ds / f"{split}.jsonl")
        out.setdefault(ds, {})[r["image_id"]] = {
            "image_id": r["image_id"],
            **merge_one(r, priors[ds].get(r["image_id"]), k, fd, fr),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--prior", required=True, type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--prior-k", type=int, default=40)
    p.add_argument("--f-drop", type=float, default=0.1)
    p.add_argument("--f-rest", type=float, default=0.3)
    p.add_argument("--grid", action="store_true", help="dev calibration of the two factors")
    p.add_argument("--images", type=Path, default=None, help="image list for --grid scoring")
    args = p.parse_args()
    if args.grid:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evaluate import score_dataset

        subset = json.loads(args.images.read_text())
        rows = []
        for fd in (0.0, 0.05, 0.1, 0.3, 1.0):
            for fr in (0.0, 0.1, 0.3, 0.5, 1.0):
                m = merged(args.run, args.prior, args.split, args.prior_k, fd, fr)
                aps = [
                    score_dataset(ds, args.split, m.get(ds, {}), images=subset[ds])["mAP"]
                    for ds in subset
                ]
                rows.append((100 * sum(aps) / len(aps), fd, fr))
                print(f"f_drop {fd:<5} f_rest {fr:<5} mAP {rows[-1][0]:.2f}", flush=True)
        best = max(rows)
        print(f"best: f_drop {best[1]} f_rest {best[2]} mAP {best[0]:.2f}")
        return
    m = merged(args.run, args.prior, args.split, args.prior_k, args.f_drop, args.f_rest)
    base = args.run.parent / f"{args.run.name}_m{args.f_drop:g}_{args.f_rest:g}"
    for ds, recs in m.items():
        (base / ds).mkdir(parents=True, exist_ok=True)
        (base / ds / f"{args.split}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs.values()) + "\n"
        )
    print(f"wrote {base} ({sum(len(v) for v in m.values())} images)")


if __name__ == "__main__":
    main()

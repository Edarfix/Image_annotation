"""Combine detector scores with verifier P(yes) (CPU).

new score = s^(1 - alpha) * p^alpha for verified boxes; boxes beyond the verified top-K get
s^(1 - alpha) * p_rest^alpha (p_rest: a constant, tuned on dev).

Usage: uv run python scripts/sota/rescore.py --pred DIR --verify DIR --out DIR --split valid
       --group dev --alpha 0.5 [--p-rest 0.1] [--grid]  (--grid: print dev mAP for a grid)
       [--combine geo|lin] [--images LIST.json (score this subset)] [--k K (first K answers)]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import group, read_predictions, score_dataset, summarise


def rescore(pred: dict, ver: dict, alpha: float, p_rest: float, combine: str = "geo") -> dict:
    """geo: s^(1-a) p^a (p = p_rest beyond the verified boxes or when p is None);
    lin: a p + (1-a) s for verified boxes, s * p_rest for the others."""
    out = {}
    for iid, rec in pred.items():
        ps = ver.get(iid, {}).get("p_yes", [])
        if combine == "geo":
            scores = [
                (s ** (1 - alpha))
                * ((ps[i] if i < len(ps) and ps[i] is not None else p_rest) ** alpha)
                for i, s in enumerate(rec["scores"])
            ]
        else:
            scores = [
                alpha * ps[i] + (1 - alpha) * s if i < len(ps) and ps[i] is not None else s * p_rest
                for i, s in enumerate(rec["scores"])
            ]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out[iid] = {
            "image_id": iid,
            "boxes": [rec["boxes"][i] for i in order],
            "scores": [scores[i] for i in order],
            "labels": [rec["labels"][i] for i in order],
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, type=Path)
    p.add_argument("--verify", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--split", default="valid")
    p.add_argument("--group", default="dev")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--p-rest", type=float, default=0.1)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--parity", default="all", choices=["all", "odd", "even"])
    p.add_argument("--combine", default="geo", choices=["geo", "lin"])
    p.add_argument("--images", type=Path, default=None, help="score only this subset (JSON)")
    p.add_argument("--k", type=int, default=0, help="use only the first K verifier answers")
    args = p.parse_args()
    subset = json.loads(args.images.read_text()) if args.images else None
    data = {}
    for d in group(args.group):
        f, v = args.pred / d / f"{args.split}.jsonl", args.verify / d / f"{args.split}.jsonl"
        if f.exists() and v.exists() and (subset is None or d in subset):
            ve = read_predictions(v)
            if args.k:
                ve = {i: {**r, "p_yes": r["p_yes"][: args.k]} for i, r in ve.items()}
            data[d] = (read_predictions(f), ve)
    grid = (
        [(a, r) for a in (0.0, 0.25, 0.5, 0.75, 1.0) for r in (0.0, 0.05, 0.2)]
        if args.grid
        else [(args.alpha, args.p_rest)]
    )
    for a, r in grid:
        per = {
            d: score_dataset(
                d,
                args.split,
                rescore(pr, ve, a, r, args.combine),
                args.parity,
                images=subset[d] if subset else None,
            )
            for d, (pr, ve) in data.items()
        }
        s = summarise(per)
        print(
            f"alpha {a:.2f} p_rest {r:.2f}: mAP {s['mAP']:.2f} AP50 {s['AP50']:.2f}  "
            + " ".join(f"{k[:4]} {v:.1f}" for k, v in s["per_domain"].items()),
            flush=True,
        )
    if args.out and not args.grid:
        for d, (pr, ve) in data.items():
            dest = args.out / d / f"{args.split}.jsonl"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                "\n".join(
                    json.dumps(r)
                    for r in rescore(pr, ve, args.alpha, args.p_rest, args.combine).values()
                )
                + "\n"
            )


if __name__ == "__main__":
    main()

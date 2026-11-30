"""Montages of the worst zero-shot datasets: GT boxes (green) and `five`'s top-5 boxes (red).

Two test images per dataset (the first two of lists/mt2_test.json), 12 datasets, two PNGs of
6 datasets each. Used to characterise annotation conventions by eye (ANALYSIS.md §4).

Usage: python -m ovannot.rf100vl.analysis.inspect_worst
Writes results/analysis/worst_{1,2}.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from ovannot.rf100vl.analysis.fasteval import DATA, OUT, ROOT, load_gt, load_pred, pipeline_path

WORST = [
    "canalstenosis", "ufba-425", "x-ray-id", "deeppcb", "l10ul502", "circuit-voltages",
    "varroa-mites-detection--test-set", "water-meter", "mahjong", "car-logo-detection",
    "inbreast", "electric-pylon-detection-in-rsi",
]  # fmt: skip


def main() -> None:
    mt2 = json.loads((ROOT / "configs/rf100vl/lists/mt2_test.json").read_text())
    for part in (0, 1):
        fig, axs = plt.subplots(3, 4, figsize=(18, 13))
        for j, d in enumerate(WORST[part * 6 : part * 6 + 6]):
            gt = load_gt(d)
            pr = load_pred(pipeline_path("five", d), gt)
            coco = json.loads((DATA / d / "test/_annotations.coco.json").read_text())
            files = {f"test/{im['id']}": im["file_name"] for im in coco["images"]}
            for k, key in enumerate(mt2[d][:2]):
                ax = axs.flat[2 * j + k]
                i = gt.keys.index(key)
                ax.imshow(Image.open(DATA / d / "test/images" / files[key]).convert("RGB"))
                for b, c in zip(gt.box[gt.img == i], gt.cls[gt.img == i], strict=False):
                    ax.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec="lime", lw=1.6))
                    ax.text(b[0], b[1], gt.names[c][:14], color="lime", fontsize=6, va="bottom")
                m = (pr.img == i).nonzero()[0]
                for t in m[pr.score[m].argsort()[::-1][:5]]:
                    b = pr.box[t]
                    ax.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec="red", lw=1, ls="--"))
                    ax.text(
                        b[0],
                        b[1] + b[3],
                        f"{gt.names[pr.cls[t]][:12]} {pr.score[t]:.2f}",
                        color="red",
                        fontsize=6,
                        va="top",
                    )
                ax.set_title(f"{d[:32]} {key}", fontsize=8)
                ax.axis("off")
        fig.suptitle("GT (green) vs `five` top-5 boxes (red dashed)")
        fig.tight_layout()
        fig.savefig(OUT / f"worst_{part + 1}.png", dpi=80)
        plt.close(fig)


if __name__ == "__main__":
    main()

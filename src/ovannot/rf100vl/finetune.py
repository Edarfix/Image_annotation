"""Per-dataset few-shot fine-tuning of MM-Grounding-DINO on RF100-VL (run in the container, overlay
venv with transformers 4.57.x, on one GPU).

For every dataset: fine-tune on ``train`` (the 10-shot examples) with the caption "a. b. c." (class
order = categories sorted by id; the HF loss maps class label i to the i-th "."-separated phrase,
see ``build_label_maps``). The best checkpoint is picked by mAP on the EVEN-id half of ``valid``
(selection set); the ODD half stays held out for reporting. Inference with the selected weights
reuses ``propose.MMGDinoProposer`` and writes ``<out>/ft_<model>_<tag>/<dataset>/{valid,test}.jsonl``.
No checkpoint is written to disk.

Usage: python finetune_gdino.py --model mmgdino_b --datasets a,b|@file --out DIR --tag T [--shard i/n]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ovannot.rf100vl.propose import DATA, MMGDINO, MMGDinoProposer, categories, load_rgb


def patch_hf_loss() -> None:
    """HF's GroundingDinoImageLoss offsets class labels of image i by len(label_maps[i]) instead of
    the cumulative number of label maps: wrong for batches of 3+ images. Fix it."""
    from transformers.loss import loss_grounding_dino as L

    def fixed(self, outputs, targets, indices):
        logits = outputs["logits"]
        offs, cl = 0, []
        for i, (t, (_, J)) in enumerate(zip(targets, indices, strict=False)):
            cl.append(t["class_labels"][J] + offs)
            offs += len(outputs["label_maps"][i])
        class_labels = torch.cat(cl)
        label_maps = torch.cat(outputs["label_maps"], dim=0)
        idx = self._get_source_permutation_idx(indices)
        onehot = torch.zeros_like(logits, dtype=torch.long)
        onehot[idx] = label_maps[class_labels].to(torch.long)
        return onehot

    L.GroundingDinoImageLoss._get_target_classes_one_hot = fixed


def clean(names: list[str]) -> list[str]:
    out = []
    for n in names:
        n = n.strip().lower().replace(".", " ").replace("?", " ")
        out.append(" ".join(n.split()) or "object")
    return out


def read_coco(dataset: str, split: str, ann: Path | None = None):
    """``ann``: an alternative annotation file for the split's images (distillation pseudo-labels)."""
    root = DATA / "rf100vl" / dataset / split
    coco = json.loads((ann or root / "_annotations.coco.json").read_text())
    cats = [c["id"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    cidx = {c: i for i, c in enumerate(cats)}
    anns: dict[int, list] = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    return root, coco, cats, cidx, anns


class TrainSet:
    def __init__(self, dataset: str, mean, std, ann: Path | None = None):
        root, coco, _, cidx, anns = read_coco(dataset, "train", ann)
        self.items = []
        for im in coco["images"]:
            img = load_rgb(root / "images" / im["file_name"])
            w, h = img.size
            bx, cl = [], []
            for a in anns.get(im["id"], []):
                x, y, bw, bh = a["bbox"]
                x1, y1 = min(x + bw, w), min(y + bh, h)
                x, y = max(x, 0), max(y, 0)
                if x1 - x < 1 or y1 - y < 1:
                    continue
                bx.append([(x + x1) / 2 / w, (y + y1) / 2 / h, (x1 - x) / w, (y1 - y) / h])
                cl.append(cidx[a["category_id"]])
            self.items.append((img, np.array(bx, dtype=np.float32).reshape(-1, 4), cl))
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def sample(self, scales, max_size):
        img, bx, cl = random.choice(self.items)
        bx = bx.copy()
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            bx[:, 0] = 1 - bx[:, 0]
        w, h = img.size
        s = random.choice(scales)
        r = min(s / min(w, h), max_size / max(w, h))
        img = img.resize((max(32, round(w * r)), max(32, round(h * r))), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
        return (t - self.mean) / self.std, bx, cl

    def batch(self, bs, scales, max_size):
        ss = [self.sample(scales, max_size) for _ in range(bs)]
        H = max(s[0].shape[1] for s in ss)
        W = max(s[0].shape[2] for s in ss)
        pv = torch.zeros(bs, 3, H, W)
        pm = torch.zeros(bs, H, W, dtype=torch.long)
        for i, (t, _, _) in enumerate(ss):
            pv[i, :, : t.shape[1], : t.shape[2]] = t
            pm[i, : t.shape[1], : t.shape[2]] = 1
        return pv, pm, [s[1] for s in ss], [s[2] for s in ss]


def n_tokens(tok, names):
    return len(tok(". ".join(names) + ".")["input_ids"])


def make_caption(tok, names, pos_classes, rng):
    """Caption + remap of class indices. Full class list if it fits 250 tokens, else positives of
    the batch plus random negatives (one caption per batch: the HF loss needs identical label maps)."""
    if n_tokens(tok, names) <= 250:
        keep = list(range(len(names)))
    else:
        keep = sorted(set(pos_classes))
        rest = [i for i in range(len(names)) if i not in set(keep)]
        rng.shuffle(rest)
        for i in rest:
            if n_tokens(tok, [names[j] for j in sorted([*keep, i])]) > 250:
                break
            keep = sorted([*keep, i])
    return ". ".join(names[i] for i in keep) + ".", {c: k for k, c in enumerate(keep)}


def selection_map(proposer, dataset, names, ids_parity, cap):
    """COCO mAP (maxDets 500) of the current model on valid images of the given id parity."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    root, coco, cats, _, _ = read_coco(dataset, "valid")
    ims = [im for im in coco["images"] if im["id"] % 2 == ids_parity][:cap]
    res = []
    for im in ims:
        b, s, lab = run_image(proposer, load_rgb(root / "images" / im["file_name"]), names)
        order = sorted(range(len(s)), key=lambda i: -s[i])[:500]
        res += [
            {
                "image_id": im["id"],
                "category_id": cats[lab[i]],
                "score": s[i],
                "bbox": [b[i][0], b[i][1], b[i][2] - b[i][0], b[i][3] - b[i][1]],
            }
            for i in order
        ]
    gtd = {
        "images": ims,
        "categories": coco["categories"],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in {i["id"] for i in ims}],
    }
    if not res or not gtd["annotations"]:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gtd
        gt.createIndex()
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 500]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]
    return float(p[p > -1].mean()) if (p > -1).any() else 0.0


def run_image(proposer, img, names):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return proposer(img, names)


def finetune(proposer, init_state, dataset, a, log):
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    model, tok = proposer.model, proposer.proc.tokenizer
    model.load_state_dict(init_state)
    names = clean(categories(dataset))
    ip = proposer.proc.image_processor
    ann = Path(a.train_ann) / dataset / "train.json" if a.train_ann else None
    train = TrainSet(dataset, ip.image_mean, ip.image_std, ann)
    select = a.select == "valid"  # "none": label-free (distillation), keep the final weights
    if not any(len(cl) for _, _, cl in train.items):  # e.g. the teacher kept no pseudo-box
        log(f"  {dataset}: no training box, keeping the initial weights")
        return {"best_step": 0, "sel_map": -1.0, "steps": 0, "hist": [], "train_s": 0}
    model.config.auxiliary_loss = True
    bb = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": a.lr}, {"params": bb, "lr": a.lr_backbone}], weight_decay=a.wd
    )
    base = [a.lr, a.lr_backbone]
    scales = list(range(a.min_size, a.max_short + 1, 32))
    rng = random.Random(0)
    t0 = time.time()
    best, best_step, bad, decay = -1.0, 0, 0, 1.0
    best_state = None
    hist = []

    def evaluate(step):
        nonlocal best, best_step, bad, best_state
        model.eval()
        m = selection_map(proposer, dataset, names, 0, a.sel_cap)
        model.train()
        hist.append((step, round(m, 4)))
        if m > best + 1e-4:
            best, best_step, bad = m, step, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            return True
        bad += 1
        return False

    if select:
        evaluate(0)  # zero-shot candidate: fine-tuning may only be selected if it helps
    model.train()
    step = 0
    while step < a.steps and bad < a.patience and time.time() - t0 < a.budget:
        w = min(1.0, (step + 1) / a.warmup)
        for g, b in zip(opt.param_groups, base, strict=False):
            g["lr"] = b * w * decay
        loss_sum, ok = 0.0, True
        for _ in range(a.accum):  # micro-batches of a.bs images (memory), one optimizer step
            pv, pm, bxs, cls = train.batch(a.bs, scales, a.max_size)
            pos = [c for cl in cls for c in cl]
            cap, remap = make_caption(tok, names, pos, rng)
            enc = tok([cap] * a.bs, return_tensors="pt", padding=True)
            labels = [
                {
                    "class_labels": torch.tensor([remap[c] for c in cl], dtype=torch.long),
                    "boxes": torch.from_numpy(b),
                }
                for b, cl in zip(bxs, cls, strict=False)
            ]
            labels = [{k: v.cuda() for k, v in l.items()} for l in labels]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    pixel_values=pv.cuda(),
                    pixel_mask=pm.cuda(),
                    input_ids=enc["input_ids"].cuda(),
                    attention_mask=enc["attention_mask"].cuda(),
                    token_type_ids=enc.get(
                        "token_type_ids", torch.zeros_like(enc["input_ids"])
                    ).cuda(),
                    labels=labels,
                )
            loss = out.loss
            if not torch.isfinite(loss):
                ok = False
                break
            (loss / a.accum).backward()
            loss_sum += loss.item() / a.accum
            del out, loss
        if not ok:
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        loss = torch.tensor(loss_sum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if select and step % a.eval_every == 0:
            improved = evaluate(step)
            if not improved:
                decay *= a.decay
            log(
                f"  step {step} loss {loss.item():.3f} selmAP {hist[-1][1]:.4f} best {best:.4f}@{best_step} "
                f"lr x{decay:.2f} {time.time() - t0:.0f}s"
            )
    if not select:  # no labels to select with: the last weights
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        best_step = step
    elif step % a.eval_every:
        evaluate(step)
    model.load_state_dict(best_state)
    model.eval()
    del opt, best_state
    torch.cuda.empty_cache()
    return {
        "best_step": best_step,
        "sel_map": best,
        "steps": step,
        "hist": hist,
        "train_s": round(time.time() - t0),
    }


def infer(proposer, dataset, names, split, dest, max_per_image):
    root, coco, _, _, _ = read_coco(dataset, split)
    lines = []
    for im in coco["images"]:
        b, s, lab = run_image(proposer, load_rgb(root / "images" / im["file_name"]), names)
        order = sorted(range(len(s)), key=lambda i: -s[i])[:max_per_image]
        lines.append(
            json.dumps(
                {
                    "image_id": f"{split}/{im['id']}",
                    "boxes": [[round(v, 2) for v in b[i]] for i in order],
                    "scores": [round(s[i], 5) for i in order],
                    "labels": [lab[i] for i in order],
                }
            )
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(dest)
    return len(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", required=True, choices=[k for k in MMGDINO if k.startswith("mmgdino")]
    )
    p.add_argument("--datasets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="v1")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--accum", type=int, default=1, help="micro-batches per step (batch = bs*accum)")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--patience", type=int, default=4, help="evals without improvement before stop")
    p.add_argument("--decay", type=float, default=0.3, help="lr factor on a non-improving eval")
    p.add_argument("--budget", type=float, default=480, help="training seconds per dataset")
    p.add_argument("--min-size", type=int, default=480)
    p.add_argument("--max-short", type=int, default=800)
    p.add_argument("--max-size", type=int, default=1333)
    p.add_argument("--sel-cap", type=int, default=80, help="max selection images")
    p.add_argument("--splits", default="valid,test")
    p.add_argument("--max-per-image", type=int, default=500)
    p.add_argument(
        "--train-ann",
        default=None,
        help="folder of <dataset>/train.json COCO pseudo-labels to train on instead of the "
        "train labels (distillation)",
    )
    p.add_argument(
        "--select",
        choices=["valid", "none"],
        default="valid",
        help="checkpoint selection: on the valid labels (few-shot), or none (label-free)",
    )
    a = p.parse_args()
    ds = a.datasets
    todo = Path(ds[1:]).read_text().split() if ds.startswith("@") else ds.split(",")
    si, sn = map(int, a.shard.split("/"))
    patch_hf_loss()
    torch.manual_seed(0)
    random.seed(0)
    proposer = MMGDinoProposer(MMGDINO[a.model], "cuda", 0.01, 300)
    init = {k: v.detach().to("cpu", copy=True) for k, v in proposer.model.state_dict().items()}
    out = Path(a.out) / f"ft_{a.model}_{a.tag}"

    def log(s):
        print(s, flush=True)

    for dataset in todo[si::sn]:
        if (out / dataset / "test.jsonl").exists():
            continue
        t0 = time.time()
        info = finetune(proposer, init, dataset, a, log)
        names = clean(categories(dataset))
        t1 = time.time()
        for split in a.splits.split(","):
            infer(
                proposer, dataset, names, split, out / dataset / f"{split}.jsonl", a.max_per_image
            )
        info.update(
            infer_s=round(time.time() - t1), total_s=round(time.time() - t0), dataset=dataset
        )
        (out / dataset / "ft_info.json").write_text(json.dumps(info))
        log(
            f"DONE {a.model} {dataset}: best step {info['best_step']} selmAP {info['sel_map']:.4f} "
            f"train {info['train_s']}s infer {info['infer_s']}s total {info['total_s']}s"
        )


if __name__ == "__main__":
    main()

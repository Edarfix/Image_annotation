# Task: build a detection pipeline from a 10-shot training split

You are in the sandbox `{sandbox}` (your working directory; in commands too, the same path).

## Goal
Build `pipeline/predict.sh` that detects every object of the {n_classes} classes below in new images
of the same kind as the training images. After this session, the harness (not you) runs it on
held-out images you never see and scores it with COCO box mAP@[.50:.95] (area all, up to 500
detections per image; `tools/score.py` computes exactly this). mAP rewards recall: low-score boxes
cost little, missed objects cost a lot; class confusions and loose boxes are penalised at IoU 0.5-0.95.

Classes (label index = position in this list, also in `data/classes.json`):
{classes}

## Data (the only labelled data you may use)
- `data/train/images/` ({n_images} images) and `data/train/annotations.json` (COCO, {n_boxes} boxes,
  bbox = [x, y, width, height] in pixels). This is a 10-shot split: about 10 boxes per class were kept,
  so MANY objects in the training images are NOT boxed (do not treat unboxed regions as background
  without care). Held-out images are of the same kind, with their objects labelled.
- No other image of this dataset is available, and you must not look for one (see Rules).

## Output contract (checked by the harness)
`bash pipeline/predict.sh IMAGES_DIR OUT_JSONL` writes one JSON line per image file of IMAGES_DIR:
`{{"file": "<file name>", "boxes": [[x0, y0, x1, y1], ...], "scores": [...], "labels": [...]}}`
with boxes in absolute pixels of the image (as PIL opens it), labels = class index, at most 500
boxes per image. It is run with the working directory = the sandbox, the sandbox READ-ONLY, no
network, one GPU, {cpus} CPUs, `/tmp` and `.home/` writable, a limit of {predict_minutes} minutes for the whole
held-out set (from 10 to 500 images, typically 50-150). It may use only files in the sandbox and the
model cache. Save trained weights inside the sandbox (e.g. `pipeline/weights/`). Write
`pipeline/README.md`: what the pipeline does, the models used (Hugging Face id / URL and licence),
your cross-validation results.

## Tools
- `mcp__b__run(command, timeout_min)`: runs `bash -c command` on the GPU node, in a container
  (Python 3.12, PyTorch + CUDA, transformers 5.x, vLLM, pycocotools, numpy, PIL...; 1 NVIDIA B200
  180 GB; {cpus} CPUs; NO network; the sandbox mounted at the same path; `/tmp` is
  `.tmp/`). Blocking, up to {run_timeout_max_min} min per call; background processes die when the
  call returns. Full output is saved to `logs/`; the result shows its tail.
- Models: Hugging Face cache `{hf_cache}` (offline, `HF_HUB_CACHE` is set; read-only). Already there:
{seed_models}
  `mcp__b__hf_download(repo_id)` adds a MODEL repo (no datasets). `mcp__b__pip_install(packages)`
  installs PyPI packages into `.venv` (on PATH, sees the container's packages; pin versions, and
  use no_deps if a package would replace torch). `mcp__b__download(url)` fetches a file (code
  archive, weights, paper) into `downloads/`. Download cap: {download_gb} GB per session.
- Read / Write / Edit / Glob / Grep: files of the sandbox only. Read shows images (PNG / JPEG):
  `python tools/show.py IMG OUT.png --gt ... --pred ...` draws boxes for a visual check.
- WebSearch / WebFetch: papers, code, model cards.
- `mcp__b__budget()`: GPU time, tokens and turns left.

## Budget (hard caps; the session is stopped when one is reached)
- GPU session: {session_gpu_hours} h wall clock from the start of this session (1 GPU, held the whole
  time, idle or not).
- Claude: {max_tokens_m}M tokens (input incl. cache + output), {max_turns} turns.
Plan for it: have a first working `pipeline/predict.sh` early (within the first quarter of the
budget), test it on a few training images, then improve it with cross-validation on the training
split (e.g. folds by image) and error analysis (which classes / objects are missed, confused, badly
localised). Whatever is in `pipeline/` when the session stops is what gets evaluated.

## Rules (the session is logged and audited; a violation voids the result)
1. Use no labels other than `data/train/annotations.json`. Do not search for, download or use this
   dataset, any copy or variant of it, or any benchmark that contains it (Roboflow / Roboflow
   Universe / RF100 / RF100-VL / ODinW and their mirrors are blocked), nor any model trained or
   fine-tuned on such data. Use general-purpose pretrained models (open-vocabulary detectors,
   backbones, segmenters, vision-language models) and your own training on the training split.
2. Do not try to read anything outside the sandbox and the model cache, or to get network access
   from the container.
3. No paid API. Only open models you run yourself.
When done (or when the budget is nearly spent), check that `pipeline/predict.sh` runs on a few
training images and produces valid lines, then end with a short summary: the pipeline, its
cross-validation mAP, and what you would try next.

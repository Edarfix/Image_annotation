"""Tools of the sandboxed zero-shot detection agent (workstream C, brief of 2026-11-19).

One ``Session`` = one image + its class names, bound by the harness (``agent_run.py``). The
session directory holds only ``image.<ext>`` (a copy of the test image), ``classes.json`` and
``meta.json`` (SAM 3 server address, caps); the tools never see a dataset name, a split, a path
of the dataset or any annotation. The agent (Claude through MCP, ``agent_mcp.py``; GPT through
codex + the same MCP server; an open model through ``agent_openloop.py``) calls:

- ``detect(prompts, region)``: SAM 3 (``sam3_prompt_server.py /detect_image``) on the
  original-resolution image or a crop of it, one query per prompt; boxes get ids ``<query>.<k>``.
- ``zoom(region)``: a crop of the original image, upscaled for small regions.
- ``show_boxes(ids, boxes, region)``: numbered boxes drawn on the image (or on a zoom).
- ``submit(ids, queries, boxes)``: the final answer, written to ``submission.json``.

Coordinates seen by the agent are in its frame (``meta.json`` ``coords``): ``pixel`` = pixels of
the image it is shown (the original resized to a long side <= ``max_side``, default ``MAX_SIDE``,
and optionally <= ``max_mp`` megapixels), or ``rel1000`` = relative 0-1000 on each axis (Qwen3-VL's
native box format; agent v4). Internally every box is kept in display pixels; the harness maps the
submission back to original pixels.
Stdlib + Pillow only (runs on the login node and inside the vLLM container).
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ovannot.rf100vl import common

MAX_SIDE = 1568
ZOOM_SIDE = 1024
EXAMPLE_SIDE = 1024  # 1-shot example image, long side
SHOW_THRESHOLD = 0.05  # boxes listed in the detect text
MAX_LISTED = 25  # per query
CROP_SIDE = 256  # 1-shot example crops (agent v4): long side of each enlarged labelled box
RULER = (46, 20)  # zoom / show_boxes coordinate margin (left, top), pixels (agent v4)

TOOLS = [
    {
        "name": "detect",
        "description": (
            "Run SAM 3, an open-vocabulary object detector, with short text prompts. Each prompt "
            "is one query; the detector returns every box it finds for that phrase, with a "
            "confidence score (0-1). SAM 3 understands short everyday noun phrases (e.g. 'car', "
            "'white truck', 'person wearing a helmet'), not codes, abbreviations or jargon. "
            "Boxes are numbered '<query>.<k>' (e.g. '3.1') so you can refer to them later; boxes "
            "with score >= 0.05 are listed (top 25 per query); lower-score ones are kept and can be "
            "submitted with the whole query. Optional 'region' [x0,y0,x1,y1] runs the detector on "
            "that crop only (at higher resolution, good for small objects); boxes are still "
            "returned in full-image coordinates."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "prompts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 8,
                    "description": "1 to 8 short noun phrases, one query each",
                },
                "region": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "optional crop [x0, y0, x1, y1] in image pixels",
                },
            },
            "required": ["prompts"],
        },
    },
    {
        "name": "zoom",
        "description": (
            "Return a crop [x0, y0, x1, y1] (image pixels) of the image at higher resolution, to "
            "look at small or ambiguous objects."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                }
            },
            "required": ["region"],
        },
    },
    {
        "name": "show_boxes",
        "description": (
            "Draw boxes on the image and return it, to check detections visually. Give detector "
            "ids (e.g. ['1.1', '1.2']) and/or your own boxes [{'box': [x0,y0,x1,y1], 'tag': 'a'}]. "
            "Each box is drawn with its id or tag. Optional 'region' shows only that crop, zoomed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ids": {"type": "array", "items": {"type": "string"}},
                "boxes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "box": {"type": "array", "items": {"type": "number"}},
                            "tag": {"type": "string"},
                        },
                        "required": ["box"],
                    },
                },
                "region": {"type": "array", "items": {"type": "number"}},
            },
        },
    },
    {
        "name": "submit",
        "description": (
            "Submit the final detections (call once, at the end). Three ways to include boxes, "
            "combinable: 'queries': keep every box of a detect query with score >= min_score, under "
            "a class label; 'ids': keep single detector boxes under a class label (optional score "
            "overrides the detector score); 'boxes': your own boxes with a label and a score. "
            "Labels must be exactly one of the class names. A box listed twice keeps its highest "
            "score."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "integer"},
                            "label": {"type": "string"},
                            "min_score": {"type": "number"},
                        },
                        "required": ["query", "label"],
                    },
                },
                "ids": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "score": {"type": "number"},
                        },
                        "required": ["id", "label"],
                    },
                },
                "boxes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "box": {"type": "array", "items": {"type": "number"}},
                            "label": {"type": "string"},
                            "score": {"type": "number"},
                        },
                        "required": ["box", "label", "score"],
                    },
                },
            },
        },
    },
]


def tools_for(coords: str = "pixel") -> list[dict]:
    """The tool specs for an agent working in ``coords`` (``rel1000``: 'image pixels' becomes
    relative 0-1000 coordinates in every description)."""
    if coords == "pixel":
        return TOOLS
    txt = json.dumps(TOOLS)
    txt = txt.replace("image pixels", "image coordinates (0-1000)").replace(
        "(image pixels)", "(image coordinates, 0-1000)"
    )
    return json.loads(txt)


COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
]  # fmt: skip


def _jpeg_b64(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class ToolError(Exception):
    pass


class Session:
    """State of one agent run on one image. Results are lists of MCP-style content items:
    ``{"type": "text", "text": ...}`` or ``{"type": "image", "data": b64, "mimeType": ...}``."""

    def __init__(self, sdir: Path) -> None:
        self.dir = Path(sdir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.server = meta["server"]
        self.max_calls = int(meta.get("max_calls", 20))
        self.max_turns = int(meta.get("max_turns", 0))
        self.coords = meta.get("coords", "pixel")  # agent frame: pixel | rel1000
        self.ruler = bool(meta.get("ruler", False))  # coordinate margin on zoom / show_boxes
        self.example_crops = bool(meta.get("example_crops", False))
        max_side, max_mp = int(meta.get("max_side", MAX_SIDE)), meta.get("max_mp")
        self.classes: list[str] = json.loads((self.dir / "classes.json").read_text())
        img_path = next(self.dir.glob("image.*"))
        self.orig_bytes = img_path.read_bytes()
        self.orig = common.load_rgb(io.BytesIO(self.orig_bytes))
        self.W, self.H = self.orig.size
        self.scale = min(1.0, max_side / max(self.W, self.H))  # display = orig * scale
        if max_mp:
            self.scale = min(self.scale, (float(max_mp) * 1e6 / (self.W * self.H)) ** 0.5)
        dw, dh = round(self.W * self.scale), round(self.H * self.scale)
        self.display = self.orig if self.scale == 1 else self.orig.resize((dw, dh), Image.LANCZOS)
        self.dw, self.dh = self.display.size
        # agent frame = display pixels * (fx, fy)
        self.fx, self.fy = (
            (1000 / self.dw, 1000 / self.dh) if self.coords == "rel1000" else (1.0, 1.0)
        )
        self.dets: dict[str, tuple[list[float], float]] = {}  # id -> (display box, score)
        self.queries: dict[int, list[str]] = {}  # query -> ids (score order)
        self.phrases: dict[int, str] = {}
        self.calls = 0
        self.log = self.dir / "tool_log.jsonl"
        # Variant C2: candidate boxes of a detector fusion (``five``) for this image, ids p1..pK,
        # in original pixels in prior.json (predictions only, never labels).
        self.prior: list[str] = []
        pf = self.dir / "prior.json"
        if pf.exists():
            pr = json.loads(pf.read_text())
            for k, (b, sc) in enumerate(zip(pr["boxes"], pr["scores"], strict=False), 1):
                pid = f"p{k}"
                self.dets[pid] = ([round(v * self.scale, 1) for v in b], float(sc))
                self.prior.append(pid)
            self.prior_labels = [self.classes[x] for x in pr["labels"]]
        # 1-shot setting: one annotated image of the dataset's 10-shot train split
        # (``example.<ext>`` + ``example.json`` {"boxes": original pixels, "labels": class ids}).
        self.example = None
        ef = self.dir / "example.json"
        if ef.exists():
            ex = json.loads(ef.read_text())
            img = common.load_rgb(
                next(p for p in self.dir.glob("example.*") if p.suffix != ".json")
            )
            self.example_orig = (img, ex["boxes"])
            s = min(1.0, EXAMPLE_SIDE / max(img.size))
            if s < 1:
                img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
            boxes = [[round(v * s, 1) for v in b] for b in ex["boxes"]]
            self.example = (img, boxes, [self.classes[x] for x in ex["labels"]])

    # ---- helpers -------------------------------------------------------------------------
    def to_agent(self, box) -> list[float]:
        """Display-pixel box -> the agent's frame."""
        f = (self.fx, self.fy, self.fx, self.fy)
        return [v * k for v, k in zip(box, f, strict=True)]

    def from_agent(self, box) -> list[float]:
        """Agent-frame box -> display pixels."""
        f = (self.fx, self.fy, self.fx, self.fy)
        return [float(v) / k for v, k in zip(box, f, strict=True)]

    def fmt_box(self, box) -> str:
        """A display-pixel box as the agent reads it: integers in its frame."""
        return "[" + ", ".join(str(round(v)) for v in self.to_agent(box)) + "]"

    def size_text(self) -> str:
        return f"{self.dw}x{self.dh} pixels"

    def coords_text(self) -> str:
        if self.coords == "rel1000":
            return (
                "[x0, y0, x1, y1] relative to the image size, from 0 to 1000 on each axis "
                "((0, 0) = top-left corner, (1000, 1000) = bottom-right corner)"
            )
        return "[x0, y0, x1, y1] in pixels ((0, 0) = top-left corner)"

    def example_b64(self) -> str:
        """The 1-shot example with its ground-truth boxes drawn and tagged by class."""
        img, boxes, labels = self.example
        img = img.copy()
        draw = ImageDraw.Draw(img)
        lw = max(2, round(max(img.size) / 500))
        font = ImageFont.load_default(size=max(12, round(max(img.size) / 60)))
        for b, lab in zip(boxes, labels, strict=True):
            c = COLORS[self.classes.index(lab) % len(COLORS)]
            draw.rectangle(b, outline=c, width=lw)
            tb = draw.textbbox((b[0], b[1]), lab, font=font)
            ty = b[1] - (tb[3] - tb[1]) - 2 if b[1] > (tb[3] - tb[1]) + 2 else b[1]
            draw.rectangle([b[0], ty, b[0] + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 4], fill=c)
            draw.text((b[0] + 2, ty), lab, fill=(0, 0, 0), font=font)
        return _jpeg_b64(img)

    def example_text(self) -> str:
        img, boxes, labels = self.example
        if self.coords == "rel1000":
            fx, fy = 1000 / img.width, 1000 / img.height
            boxes = [[b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy] for b in boxes]
        rows = [
            f"- {lab} [{', '.join(str(round(v)) for v in b)}]"
            for b, lab in zip(boxes, labels, strict=True)
        ]
        return f"Example image ({img.width}x{img.height} pixels), {len(rows)} boxes:\n" + "\n".join(
            rows
        )

    def example_crops_b64(self) -> str:
        """Agent v4, 1-shot display (b): each labelled box of the example, cut from the original
        example image with a margin of 25 % of its size (at least 12 px), enlarged or reduced to a
        long side of ``CROP_SIDE``, box drawn, class written under it; a grid of 4 columns
        (at most 16 boxes)."""
        img, boxes = self.example_orig
        labels = self.example[2]
        tiles = []
        font = ImageFont.load_default(size=16)
        for b, lab in list(zip(boxes, labels, strict=True))[:16]:
            w, h = b[2] - b[0], b[3] - b[1]
            m = max(12.0, 0.25 * max(w, h))
            cx0, cy0 = max(0, int(b[0] - m)), max(0, int(b[1] - m))
            cx1, cy1 = min(img.width, round(b[2] + m)), min(img.height, round(b[3] + m))
            crop = img.crop((cx0, cy0, cx1, cy1))
            f = CROP_SIDE / max(crop.size)
            crop = crop.resize(
                (max(1, round(crop.width * f)), max(1, round(crop.height * f))), Image.LANCZOS
            )
            d = ImageDraw.Draw(crop)
            c = COLORS[self.classes.index(lab) % len(COLORS)]
            d.rectangle(
                [(b[0] - cx0) * f, (b[1] - cy0) * f, (b[2] - cx0) * f, (b[3] - cy0) * f],
                outline=c,
                width=2,
            )
            tile = Image.new("RGB", (CROP_SIDE, CROP_SIDE + 24), (255, 255, 255))
            tile.paste(crop, ((CROP_SIDE - crop.width) // 2, (CROP_SIDE - crop.height) // 2))
            ImageDraw.Draw(tile).text((4, CROP_SIDE + 3), lab[:30], fill=(0, 0, 0), font=font)
            tiles.append(tile)
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        gap = 8
        grid = Image.new(
            "RGB",
            (cols * CROP_SIDE + (cols - 1) * gap, rows * (CROP_SIDE + 24) + (rows - 1) * gap),
            (255, 255, 255),
        )
        for k, t in enumerate(tiles):
            grid.paste(t, ((k % cols) * (CROP_SIDE + gap), (k // cols) * (CROP_SIDE + 24 + gap)))
        return _jpeg_b64(grid)

    def display_image_b64(self) -> str:
        return _jpeg_b64(self.display)

    def prior_overlay_b64(self) -> str:
        """The image with the candidate boxes drawn and tagged by id (C2)."""
        return self.show_boxes(ids=self.prior, _limit=False)[1]["data"]

    def prior_text(self) -> str:
        return "\n".join(
            f"{pid} {lab} {self.fmt_box(self.dets[pid][0])} {self.dets[pid][1]:.2f}"
            for pid, lab in zip(self.prior, self.prior_labels, strict=False)
        )

    def _region(self, region) -> tuple[float, float, float, float]:
        """Display-pixel region of an agent-frame ``region``; sets ``self.clip_note`` when the
        region had to be clipped to the image (frames with a ``coords`` key say so; v1-v3 runs
        clipped silently)."""
        self.clip_note = ""
        if region is None:
            return 0.0, 0.0, float(self.dw), float(self.dh)
        if len(region) != 4:
            raise ToolError("region must be [x0, y0, x1, y1]")
        x0, y0, x1, y1 = self.from_agent(region)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        cx0, cy0 = max(0.0, x0), max(0.0, y0)
        cx1, cy1 = min(float(self.dw), x1), min(float(self.dh), y1)
        lim = self.fmt_box([0, 0, self.dw, self.dh])
        if cx1 - cx0 < 4 or cy1 - cy0 < 4:
            if self.ruler and (cx1 <= cx0 or cy1 <= cy0):
                raise ToolError(
                    f"region {list(region)} is outside the image; the image spans {lim}"
                )
            raise ToolError("region is empty or smaller than 4 pixels")
        tol = 0.01 * max(self.dw, self.dh)
        if self.ruler and (cx0 - x0 > tol or cy0 - y0 > tol or x1 - cx1 > tol or y1 - cy1 > tol):
            self.clip_note = (
                f" (region {list(region)} extends beyond the image, which spans {lim}: "
                f"clipped to {self.fmt_box([cx0, cy0, cx1, cy1])})"
            )
        return cx0, cy0, cx1, cy1

    def _crop_orig(self, r) -> tuple[Image.Image, tuple[int, int]]:
        s = self.scale
        ox0, oy0 = int(r[0] / s), int(r[1] / s)
        ox1, oy1 = min(self.W, round(r[2] / s)), min(self.H, round(r[3] / s))
        return self.orig.crop((ox0, oy0, ox1, oy1)), (ox0, oy0)

    def _sam3(self, data: bytes, phrases: list[str]) -> dict:
        body = json.dumps(
            {"image_b64": base64.b64encode(data).decode(), "phrases": phrases}
        ).encode()
        req = urllib.request.Request(
            f"http://{self.server}/detect_image",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=300) as resp:
            return json.loads(resp.read())["results"]

    def _label(self, name: str) -> int:
        if name in self.classes:
            return self.classes.index(name)
        low = [c.lower().strip() for c in self.classes]
        if str(name).lower().strip() in low:
            return low.index(str(name).lower().strip())
        raise ToolError(f"unknown label {name!r}; labels must be one of {json.dumps(self.classes)}")

    # ---- dispatch ------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> tuple[list[dict], bool]:
        """Run one tool; returns (content items, is_error). Logs every call."""
        t0 = time.time()
        args = args or {}
        try:
            if name != "submit" and self.calls >= self.max_calls:
                raise ToolError(
                    f"tool budget exhausted ({self.max_calls} calls): call submit now with what "
                    "you have."
                )
            if name != "submit":
                self.calls += 1
            fn = {
                "detect": self.detect,
                "zoom": self.zoom,
                "show_boxes": self.show_boxes,
                "submit": self.submit,
            }.get(name)
            if fn is None:
                raise ToolError(f"unknown tool {name!r}")
            out, err = fn(**args), False
        except ToolError as e:
            out, err = [{"type": "text", "text": f"Error: {e}"}], True
        except (TypeError, AttributeError, KeyError, ValueError) as e:
            # malformed arguments (e.g. ids given as plain strings): an error the agent can read,
            # never a crash of the run (agent v4; v3 let these exceptions end the run)
            out, err = (
                [{"type": "text", "text": f"Error: bad arguments ({type(e).__name__}: {e})"}],
                True,
            )
        with self.log.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "t": round(time.time() - t0, 2),
                        "tool": name,
                        "args": args,
                        "error": err,
                        "text": next((c["text"][:300] for c in out if c["type"] == "text"), ""),
                        "n_images": sum(c["type"] == "image" for c in out),
                    }
                )
                + "\n"
            )
        return out, err

    # ---- tools ---------------------------------------------------------------------------
    def detect(self, prompts: list[str], region=None) -> list[dict]:
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = [p.strip() for p in prompts if str(p).strip()][:8]
        if not prompts:
            raise ToolError("give at least one prompt")
        r = self._region(region)
        if region is None:
            data, off = self.orig_bytes, (0, 0)
        else:
            crop, off = self._crop_orig(r)
            data = _png_bytes(crop)
        res = self._sam3(data, prompts)
        lines = []
        for ph in prompts:
            q = len(self.queries) + 1
            ids = []
            for k, (b, sc) in enumerate(zip(res[ph]["boxes"], res[ph]["scores"], strict=False), 1):
                box = [
                    round((b[0] + off[0]) * self.scale, 1),
                    round((b[1] + off[1]) * self.scale, 1),
                    round((b[2] + off[0]) * self.scale, 1),
                    round((b[3] + off[1]) * self.scale, 1),
                ]
                did = f"{q}.{k}"
                self.dets[did] = (box, float(sc))
                ids.append(did)
            self.queries[q] = ids
            self.phrases[q] = ph
            scores = [self.dets[i][1] for i in ids]
            n5, n2, n05 = (sum(s >= t for s in scores) for t in (0.5, 0.2, SHOW_THRESHOLD))
            where = "" if region is None else f" in region {self.fmt_box(r)}{self.clip_note}"
            lines.append(
                f"query {q}: {ph!r}{where}: {n5} boxes with score >= 0.5, {n2} >= 0.2, "
                f"{n05} >= 0.05 ({len(ids)} >= 0.01 kept)"
            )
            for did in ids[:MAX_LISTED]:
                box, sc = self.dets[did]
                if sc < SHOW_THRESHOLD:
                    break
                lines.append(f"  {did} {self.fmt_box(box)} {sc:.2f}")
            if n05 > MAX_LISTED:
                lines.append(f"  ... {n05 - MAX_LISTED} more listed-score boxes not shown")
        return [{"type": "text", "text": "\n".join(lines)}]

    def _render(self, region) -> tuple[Image.Image, float, tuple[float, float]]:
        """Display image or a zoomed crop; returns (image, px per display px, origin)."""
        if region is None:
            return self.display.copy(), 1.0, (0.0, 0.0)
        r = self._region(region)
        crop, _ = self._crop_orig(r)
        rw, rh = r[2] - r[0], r[3] - r[1]
        target = min(ZOOM_SIDE, max(512, max(crop.size)))
        f = target / max(rw, rh)
        img = crop.resize((max(1, round(rw * f)), max(1, round(rh * f))), Image.LANCZOS)
        return img, f, (r[0], r[1])

    def zoom(self, region) -> list[dict]:
        img, f, origin = self._render(region)
        r = self._region(region)
        if self.ruler:
            img = self._with_ruler(img, f, origin)
            text = (
                f"zoom of {self.fmt_box(r)}{self.clip_note} shown at {img.size[0] - RULER[0]}x"
                f"{img.size[1] - RULER[1]} ({f:.2f}x the image as first shown); the top and left "
                "margins mark image coordinates, which every tool uses."
            )
        else:
            text = (
                f"zoom of [{', '.join(str(round(v)) for v in r)}] shown at "
                f"{img.size[0]}x{img.size[1]} ({f:.2f}x); coordinates in other tools stay "
                "full-image pixels."
            )
        return [
            {"type": "text", "text": text},
            {"type": "image", "data": _jpeg_b64(img), "mimeType": "image/jpeg"},
        ]

    def _with_ruler(self, img: Image.Image, f: float, origin) -> Image.Image:
        """``img`` (display region starting at ``origin``, ``f`` image px per display px) with a
        white margin on the left and top holding ticks labelled in the agent's frame."""
        L, T = RULER
        out = Image.new("RGB", (img.width + L, img.height + T), (255, 255, 255))
        out.paste(img, (L, T))
        d = ImageDraw.Draw(out)
        font = ImageFont.load_default(size=12)
        for axis, n_px, k, o in (
            (0, img.width, self.fx, origin[0]),
            (1, img.height, self.fy, origin[1]),
        ):
            a0, a1 = o * k, (o + n_px / f) * k  # agent-frame span of this axis
            span = max(a1 - a0, 1e-6)
            raw = span / 6
            mag = 10 ** int(f"{raw:e}".split("e")[1])
            step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
            v = (int(a0 // step) + 1) * step if a0 % step else a0
            while v <= a1 + 1e-9:
                p = (v / k - o) * f
                lab = f"{v:g}"
                if axis == 0:
                    x = L + p
                    d.line([x, T - 6, x, T - 1], fill=(0, 0, 0), width=1)
                    tw = d.textlength(lab, font=font)
                    d.text(
                        (min(max(L, x - tw / 2), out.width - tw), 1), lab, fill=(0, 0, 0), font=font
                    )
                else:
                    y = T + p
                    d.line([L - 6, y, L - 1, y], fill=(0, 0, 0), width=1)
                    tw = d.textlength(lab, font=font)
                    d.text(
                        (max(0, L - 8 - tw), min(max(T, y - 7), out.height - 14)),
                        lab,
                        fill=(0, 0, 0),
                        font=font,
                    )
                v += step
        return out

    def show_boxes(self, ids=None, boxes=None, region=None, _limit=True) -> list[dict]:
        items = []
        for did in ids or []:
            if did not in self.dets:
                raise ToolError(f"unknown detector id {did!r}")
            items.append((self.dets[did][0], did))
        for i, b in enumerate(boxes or []):
            if not isinstance(b, dict) or len(b.get("box", [])) != 4:
                raise ToolError("each item of 'boxes' must be {'box': [x0,y0,x1,y1], 'tag': str}")
            items.append((self.from_agent(b["box"]), str(b.get("tag", f"b{i + 1}"))))
        if not items:
            raise ToolError("give ids and/or boxes")
        if _limit and len(items) > 60:
            raise ToolError("at most 60 boxes per call")
        img, f, (ox, oy) = self._render(region)
        draw = ImageDraw.Draw(img)
        lw = max(2, round(max(img.size) / 500))
        font = ImageFont.load_default(size=max(12, round(max(img.size) / 60)))
        for n, (box, tag) in enumerate(items):
            c = COLORS[n % len(COLORS)]
            x0, y0, x1, y1 = (
                (box[0] - ox) * f,
                (box[1] - oy) * f,
                (box[2] - ox) * f,
                (box[3] - oy) * f,
            )
            draw.rectangle([x0, y0, x1, y1], outline=c, width=lw)
            tb = draw.textbbox((x0, y0), tag, font=font)
            ty = y0 - (tb[3] - tb[1]) - 2 if y0 > (tb[3] - tb[1]) + 2 else y0
            draw.rectangle([x0, ty, x0 + tb[2] - tb[0] + 4, ty + tb[3] - tb[1] + 4], fill=c)
            draw.text((x0 + 2, ty), tag, fill=(0, 0, 0), font=font)
        text = f"{len(items)} boxes drawn"
        if self.ruler and _limit:
            img = self._with_ruler(img, f, (ox, oy))
            text += f"{self.clip_note}; the top and left margins mark image coordinates"
        return [
            {"type": "text", "text": text},
            {"type": "image", "data": _jpeg_b64(img), "mimeType": "image/jpeg"},
        ]

    def submit(self, queries=None, ids=None, boxes=None) -> list[dict]:
        best: dict[tuple, float] = {}  # (display box tuple, label) -> score
        src: dict[tuple, str] = {}  # (box, label) -> detector id it came from (C2 merge)
        for q in queries or []:
            qi = int(q["query"])
            if qi not in self.queries:
                raise ToolError(f"unknown query {qi}")
            lab, ms = self._label(q["label"]), float(q.get("min_score", 0.0))
            for did in self.queries[qi]:
                box, sc = self.dets[did]
                if sc >= ms:
                    k = (tuple(box), lab)
                    best[k] = max(best.get(k, 0.0), sc)
        for it in ids or []:
            if it.get("id") not in self.dets:
                raise ToolError(f"unknown detector id {it.get('id')!r}")
            box, sc = self.dets[it["id"]]
            sc = float(it["score"]) if it.get("score") is not None else sc
            k = (tuple(box), self._label(it["label"]))
            best[k] = max(best.get(k, 0.0), sc)
            src[k] = it["id"]
        for b in boxes or []:
            if len(b.get("box", [])) != 4:
                raise ToolError("each box must be [x0, y0, x1, y1]")
            x0, y0, x1, y1 = self.from_agent(b["box"])
            x0, x1 = sorted((max(0.0, x0), min(float(self.dw), x1)))
            y0, y1 = sorted((max(0.0, y0), min(float(self.dh), y1)))
            if x1 - x0 < 1 or y1 - y0 < 1:
                raise ToolError(f"degenerate box {b['box']}")
            k = ((x0, y0, x1, y1), self._label(b["label"]))
            best[k] = max(best.get(k, 0.0), float(b.get("score", 0.5)))
        dets = sorted(best.items(), key=lambda kv: -kv[1])[:500]
        s = self.scale
        sub = {
            "boxes": [
                [
                    round(max(0.0, bx[0] / s), 2),
                    round(max(0.0, bx[1] / s), 2),
                    round(min(self.W, bx[2] / s), 2),
                    round(min(self.H, bx[3] / s), 2),
                ]
                for (bx, _), _ in dets
            ],
            "scores": [round(min(1.0, max(0.0, sc)), 5) for _, sc in dets],
            "labels": [lab for (_, lab), _ in dets],
            "src": [src.get(k) for k, _ in dets],
        }
        (self.dir / "submission.json").write_text(json.dumps(sub))
        per = {}
        for lab in sub["labels"]:
            per[self.classes[lab]] = per.get(self.classes[lab], 0) + 1
        return [
            {
                "type": "text",
                "text": f"Submitted {len(dets)} detections {json.dumps(per)}. The task is "
                "complete: stop now.",
            }
        ]

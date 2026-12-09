#!/usr/bin/env python3
"""pixel_text_swap.py — Pixel-perfect text replacement in screenshots.

Replace text in UI screenshots by copying existing glyph pixels from the same
image.  No AI generation, no font rendering — every output pixel comes from
the original image.

Usage:
  # Auto-locate via OCR (macOS only):
  python3 pixel_text_swap.py --image in.jpg --from 138 --to 338 --auto --out out.jpg

  # Manual bbox:
  python3 pixel_text_swap.py --image in.jpg --from 138 --to 338 --bbox "x,y,w,h" --out out.jpg

Dependencies: pillow, numpy
OCR auto-locate requires: compiled ocr_locate binary (macOS Vision Framework)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class BBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def clamp(self, W: int, H: int) -> "BBox":
        x = max(0, min(self.x, W))
        y = max(0, min(self.y, H))
        x2 = max(0, min(self.x2, W))
        y2 = max(0, min(self.y2, H))
        return BBox(x, y, max(0, x2 - x), max(0, y2 - y))

    def expand(self, pad: int, W: int, H: int) -> "BBox":
        return BBox(self.x - pad, self.y - pad, self.w + 2 * pad, self.h + 2 * pad).clamp(W, H)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_bbox(s: str) -> BBox:
    """Parse 'x,y,w,h' string into a BBox."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid bbox '{s}', expected x,y,w,h")
    x, y, w, h = (int(float(p)) for p in parts)
    return BBox(x, y, w, h)


def parse_samples(items: List[str]) -> Dict[str, BBox]:
    """Parse --sample arguments like '9:x,y,w,h'."""
    out: Dict[str, BBox] = {}
    for it in items:
        if ":" not in it:
            raise ValueError(f"Invalid --sample '{it}', expected like 9:x,y,w,h")
        k, v = it.split(":", 1)
        k = k.strip()
        if len(k) != 1:
            raise ValueError(f"Sample key must be a single character, got '{k}'")
        out[k] = parse_bbox(v)
    return out


# ---------------------------------------------------------------------------
# Image analysis
# ---------------------------------------------------------------------------

def _median_border_rgb(region_rgb: np.ndarray, border: int = 2) -> np.ndarray:
    """Estimate background color from border pixels of a region."""
    h, w, _ = region_rgb.shape
    b = min(border, h // 2, w // 2)
    if b <= 0:
        return np.median(region_rgb.reshape(-1, 3).astype(np.float32), axis=0)
    parts = [
        region_rgb[0:b, :, :].reshape(-1, 3),
        region_rgb[h - b : h, :, :].reshape(-1, 3),
        region_rgb[:, 0:b, :].reshape(-1, 3),
        region_rgb[:, w - b : w, :].reshape(-1, 3),
    ]
    return np.median(np.vstack(parts).astype(np.float32), axis=0)


def _ink_mask(patch_rgb: np.ndarray, thresh: float = 18.0) -> np.ndarray:
    """Return boolean mask of ink (non-background) pixels."""
    bg = _median_border_rgb(patch_rgb, border=2)
    diff = np.linalg.norm(patch_rgb.astype(np.float32) - bg[None, None, :], axis=2)
    return diff > thresh


def refine_bbox(img_rgb: np.ndarray, approx: BBox, pad: int = 12, thresh: float = 18.0) -> BBox:
    """Refine an approximate bbox by tightening to actual ink pixels."""
    H, W, _ = img_rgb.shape
    win = approx.expand(pad, W, H)
    if win.w <= 0 or win.h <= 0:
        return approx.clamp(W, H)

    region = img_rgb[win.y : win.y2, win.x : win.x2, :]
    bg = _median_border_rgb(region, border=2)
    diff = np.linalg.norm(region.astype(np.float32) - bg[None, None, :], axis=2)
    mask = diff > thresh
    if not mask.any():
        return approx.clamp(W, H)

    ys, xs = np.where(mask)
    refined = BBox(
        win.x + int(xs.min()),
        win.y + int(ys.min()),
        int(xs.max()) - int(xs.min()) + 1,
        int(ys.max()) - int(ys.min()) + 1,
    )
    return refined.clamp(W, H)


# ---------------------------------------------------------------------------
# Character segmentation
# ---------------------------------------------------------------------------

def segment_digit_columns(region_rgb: np.ndarray, n: int, bg_thresh: float = 18.0) -> List[Tuple[int, int]]:
    """Heuristic segmentation based on ink columns (for variable-width chars)."""
    bg = _median_border_rgb(region_rgb, border=2)
    diff = np.linalg.norm(region_rgb.astype(np.float32) - bg[None, None, :], axis=2)
    mask = diff > bg_thresh
    col = mask.sum(axis=0)
    on = col > 0

    spans: List[Tuple[int, int]] = []
    i = 0
    W = on.shape[0]
    while i < W:
        if not on[i]:
            i += 1
            continue
        j = i
        while j < W and on[j]:
            j += 1
        spans.append((i, j))
        i = j

    if len(spans) == n:
        return spans
    return []


def equal_split_spans(total_width: int, n: int) -> List[Tuple[int, int]]:
    """Split [0, total_width) into n equal-width integer spans."""
    if n <= 0:
        return []
    spans: List[Tuple[int, int]] = []
    for k in range(n):
        x0 = int(round(k * total_width / float(n)))
        x1 = int(round((k + 1) * total_width / float(n)))
        if k == n - 1:
            x1 = total_width
        spans.append((x0, x1))
    return spans


# ---------------------------------------------------------------------------
# Glyph blitting
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Glyph:
    pixels: np.ndarray
    mask: np.ndarray
    top: int

    @property
    def width(self):
        return self.mask.shape[1]


def extract(patch, mask, ch):
    ys, xs = np.where(mask)
    if not xs.size:
        raise SystemExit(f"No ink for {ch!r}; check the sample or segmentation.")
    box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    return Glyph(patch[box], mask[box], int(ys.min()))


def verify_saved(path, box, expected):
    with Image.open(path) as saved:
        crop = saved.crop((box.x, box.y, box.x2, box.y2)).convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        name = Path(tmp) / "crop.png"
        border = tuple(int(v) for v in _median_border_rgb(np.array(crop)))
        crop = ImageOps.expand(crop, max(2, crop.height // 10), fill=border)
        crop.resize((crop.width * 3, crop.height * 3)).save(name)
        readings = {}
        for mode in ("7", "13"):
            try:
                result = subprocess.run(["tesseract", str(name), "stdout", "--psm", mode,
                                         "-c", "tessedit_char_whitelist=" + "".join(sorted(ALLOWED_CHARS))],
                                        capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SystemExit(f"OCR verification failed: {exc}")
            if result.returncode:
                raise SystemExit(f"OCR verification failed: {result.stderr.strip()}")
            readings[mode] = result.stdout.rstrip("\r\n")
    return {"expected": expected, "observed": readings,
            "passed": all(value == expected for value in readings.values())}


# ---------------------------------------------------------------------------
# Diff reporting
# ---------------------------------------------------------------------------

def compute_diff(a_rgb: np.ndarray, b_rgb: np.ndarray) -> dict:
    """Compute pixel-level diff statistics between two images."""
    if a_rgb.shape != b_rgb.shape:
        return {"changed": None, "reason": "shape_mismatch"}
    diff = np.any(a_rgb != b_rgb, axis=2)
    changed = int(diff.sum())
    if changed == 0:
        return {"changed": 0, "bbox": None}
    ys, xs = np.where(diff)
    return {
        "changed": changed,
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1],
    }


# ---------------------------------------------------------------------------
# OCR auto-locate
# ---------------------------------------------------------------------------

def find_ocr_binary() -> Optional[str]:
    """Find the ocr_locate binary next to this script or in PATH."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "ocr_locate",
        Path("ocr_locate"),
    ]
    for c in candidates:
        if c.is_file() and os.access(str(c), os.X_OK):
            return str(c)
    return None


def auto_locate(image_path: str, search_text: str, index: int = 0) -> BBox:
    """Use ocr_locate binary to find text bbox via macOS Vision OCR."""
    binary = find_ocr_binary()
    if binary is None:
        raise SystemExit(
            "OCR binary 'ocr_locate' not found. Build it first:\n"
            "  make build\n"
            "Or provide --bbox manually instead of --auto."
        )

    try:
        result = subprocess.run(
            [binary, image_path, search_text],
            capture_output=True, text=True, timeout=30,
        )
    except FileNotFoundError:
        raise SystemExit(f"Cannot execute OCR binary: {binary}")
    except subprocess.TimeoutExpired:
        raise SystemExit("OCR timed out (30s). The image may be too large.")

    if result.returncode != 0:
        raise SystemExit(f"OCR failed:\n{result.stderr}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"OCR returned invalid JSON:\n{result.stdout[:500]}")

    matches = data.get("matches", [])
    if not matches:
        all_texts = data.get("all_texts", [])
        texts_preview = "\n".join(f"  - \"{t['text']}\"" for t in all_texts[:20])
        raise SystemExit(
            f"OCR found no match for \"{search_text}\".\n"
            f"Recognized texts:\n{texts_preview}\n"
            f"Try adjusting the search text."
        )

    if index >= len(matches):
        raise SystemExit(
            f"Only {len(matches)} match(es) found, but --auto-index {index} requested."
        )

    bbox = matches[index]["bbox"]
    return BBox(bbox[0], bbox[1], bbox[2], bbox[3])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALLOWED_CHARS = set("0123456789.-,¥$€£₽ ")


def require_distinct_paths(paths):
    existing = [path for path in paths if path.exists()]
    if len(paths) != len(set(paths)) or any(a.samefile(b) for a, b in combinations(existing, 2)):
        raise SystemExit("Image, output and report paths must be distinct.")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pixel-perfect text replacement in screenshots by copying existing glyph pixels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Auto-locate and replace:\n"
            "  %(prog)s --image shot.jpg --from 138 --to 338 --auto --out out.jpg\n\n"
            "  # Manual bbox:\n"
            '  %(prog)s --image shot.jpg --from 138 --to 338 --bbox "100,200,90,40" --out out.jpg\n\n'
            "  # With external character sample:\n"
            '  %(prog)s --image shot.jpg --from 138 --to 938 --bbox "100,200,90,40" --sample "9:500,200,30,40" --out out.jpg'
        ),
    )
    ap.add_argument("--image", required=True, help="Input image path")
    ap.add_argument("--from", dest="from_text", required=True, help="Original text")
    ap.add_argument("--to", dest="to_text", required=True, help="Replacement text (right-aligned when length changes)")
    ap.add_argument("--out", required=True, help="Output image path")

    loc = ap.add_mutually_exclusive_group()
    loc.add_argument("--bbox", help='Bounding box of the source text: "x,y,w,h"')
    loc.add_argument("--auto", action="store_true", help="Auto-locate text via OCR (macOS only)")

    ap.add_argument("--auto-index", type=int, default=0, help="When multiple OCR matches, use the Nth (default: 0)")
    ap.add_argument("--sample", action="append", default=[], help='External character sample: "C:x,y,w,h" (repeatable)')
    ap.add_argument("--split", choices=["auto", "equal", "mask"], default="auto", help="Prefer ink runs, otherwise equal cells (default: auto)")
    ap.add_argument("--refine-pad", type=int, default=12, help="Bbox refinement padding in pixels (default: 12)")
    ap.add_argument("--refine-thresh", type=float, default=18.0, help="Ink detection threshold (default: 18.0)")
    ap.add_argument("--seg-thresh", type=float, default=18.0, help="Segmentation threshold for --split mask")
    ap.add_argument("--target-pad", type=int, default=2, help="Extra bbox padding after refinement (default: 2)")
    ap.add_argument("--digit-pad-x", type=int, default=0, help="Extra horizontal padding per character cell")
    ap.add_argument("--verify", action="store_true", help="Require exact saved-image OCR in both Tesseract modes")
    ap.add_argument("--report", default="", help="Save detailed JSON report to file")
    ap.add_argument("--quality", type=int, default=95, help="JPEG output quality 1-100 (default: 95)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = ap.parse_args()

    from_text = str(args.from_text)
    to_text = str(args.to_text)

    if not from_text or not to_text:
        raise SystemExit("Both text arguments must be nonempty.")

    if args.verify and to_text != to_text.strip(" "):
        raise SystemExit("--verify cannot measure leading or trailing spaces.")

    if not (set(from_text).issubset(ALLOWED_CHARS) and set(to_text).issubset(ALLOWED_CHARS)):
        bad = (set(from_text) | set(to_text)) - ALLOWED_CHARS
        raise SystemExit(f"Unsupported character(s): {bad}. Allowed: digits, -, ., comma, currency symbols, space")

    if not args.bbox and not args.auto:
        raise SystemExit("Provide either --bbox or --auto to locate the text.")

    # Load image
    img_path = Path(args.image).expanduser()
    if not img_path.is_file():
        raise SystemExit(f"Image not found: {img_path}")

    out_path = Path(args.out).expanduser()
    paths = [img_path.resolve(), out_path.resolve()]
    if args.report:
        paths.append(Path(args.report).expanduser().resolve())
    require_distinct_paths(paths)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(img_path).convert("RGB")
    a_rgb = np.array(img)
    H, W, _ = a_rgb.shape

    # Locate text
    if args.auto:
        approx = auto_locate(str(img_path), from_text, index=args.auto_index)
    else:
        approx = parse_bbox(args.bbox)

    approx = approx.clamp(W, H)
    refined = refine_bbox(a_rgb, approx, pad=args.refine_pad, thresh=args.refine_thresh)
    target = refined.expand(args.target_pad, W, H)

    if min(target.w, target.h) <= 0:
        raise SystemExit("Empty target box.")
    region = a_rgb[target.y : target.y2, target.x : target.x2, :]

    # Segment into character cells
    n = len(from_text)
    reflow = n != len(to_text)
    spans = segment_digit_columns(region, n, args.seg_thresh)
    if (reflow or args.split == "mask") and not spans:
        raise SystemExit("Cannot isolate every glyph; adjust the box or --seg-thresh.")
    if not reflow and (args.split == "equal" or not spans):
        spans = equal_split_spans(target.w, n)

    if args.digit_pad_x:
        if reflow or args.digit_pad_x < 0:
            raise SystemExit("Horizontal cell padding requires equal-length text and nonnegative padding.")
        spans = [(max(0, lo-args.digit_pad_x), min(target.w, hi+args.digit_pad_x)) for lo, hi in spans]
        padding_ink = _ink_mask(region, args.seg_thresh)
        if any(padding_ink[:, lo:hi].any() for (_, hi), (lo, _) in zip(spans, spans[1:]) if lo < hi):
            raise SystemExit("Horizontal cell padding overlaps neighboring ink.")

    ink = _ink_mask(region, args.seg_thresh)
    bg = _median_border_rgb(region)
    bank = {}
    digit_bottoms = []
    digit_boxes = []
    for ch, (left, right) in zip(from_text, spans):
        digit_boxes.append(BBox(target.x + left, target.y, right-left, target.h))
        mask = ink[:, left:right]
        if ch == " ":
            continue
        glyph = extract(region[:, left:right], mask, ch)
        if ch.isdigit():
            digit_bottoms.append(glyph.top + glyph.mask.shape[0])
        bank.setdefault(ch, glyph)

    baseline = int(np.median(digit_bottoms)) if digit_bottoms else refined.y2 - target.y
    for ch, box in parse_samples(args.sample).items():
        if ch in bank or ch not in to_text:
            continue
        if box != box.clamp(W, H) or min(box.w, box.h) <= 0:
            raise SystemExit(f"Invalid sample box for {ch!r}.")
        patch = a_rgb[box.y:box.y2, box.x:box.x2]
        glyph = extract(patch, _ink_mask(patch, args.seg_thresh), ch)
        glyph.top = baseline - glyph.mask.shape[0]
        if ch == "-":
            glyph.top = (target.h - glyph.mask.shape[0]) // 2
        bank[ch] = glyph

    missing = set(to_text) - bank.keys() - {" "}
    if missing:
        raise SystemExit(f"Missing glyphs: {sorted(missing)}. Provide --sample.")
    planned = []
    erase = []
    if reflow:
        if " " in from_text + to_text:
            raise SystemExit("Reflow requires visible, separately segmented glyphs.")
        gaps = [b[0]-a[1] for a, b in zip(spans, spans[1:])]
        gap = max(1, int(round(np.median(gaps)))) if gaps else 1
        right = target.x + spans[-1][1]
        for ch in reversed(to_text):
            glyph = bank[ch]
            x = right - glyph.width
            planned.append((x, glyph))
            right = x - gap
        erase = list(range(n))
    else:
        for i, (old, new) in enumerate(zip(from_text, to_text)):
            if old == new:
                continue
            erase.append(i)
            if new != " ":
                left, right = spans[i]
                glyph = bank[new]
                x = target.x + (left + right - glyph.width)//2
                if x < target.x or x + glyph.width > target.x2:
                    raise SystemExit("Replacement does not fit the destination.")
                planned.append((x, glyph))

    left = min([target.x] + [x for x, _ in planned])
    if left < 0:
        raise SystemExit("Insufficient space to the left.")
    output_box = BBox(left, target.y, target.x2-left, target.h)
    canvas = a_rgb[target.y:target.y2, left:target.x2].copy()
    occupied = np.linalg.norm(canvas.astype(float)-bg, axis=2) > args.seg_thresh
    if occupied[:, :target.x-left].any():
        raise SystemExit("Reflow would overwrite adjacent content.")
    for i in erase:
        lo, hi = spans[i]
        slot = slice(target.x-left+lo, target.x-left+hi)
        canvas[:, slot][ink[:, lo:hi]] = bg
        occupied[:, slot] &= ~ink[:, lo:hi]
    for x, glyph in planned:
        y = glyph.top
        if y < 0 or y + glyph.mask.shape[0] > target.h:
            raise SystemExit("Sample height exceeds the target line.")
        slot = np.s_[y:y+glyph.mask.shape[0], x-left:x-left+glyph.width]
        if np.any(occupied[slot] & glyph.mask):
            raise SystemExit("Replacement overlaps another glyph.")
        canvas[slot][glyph.mask] = glyph.pixels[glyph.mask]
        occupied[slot] |= glyph.mask
    b_rgb = a_rgb.copy()
    b_rgb[target.y:target.y2, left:target.x2] = canvas

    # Save output
    out_suffix = out_path.suffix.lower()
    if out_suffix in (".jpg", ".jpeg"):
        Image.fromarray(b_rgb).save(out_path, quality=args.quality)
    elif out_suffix == ".png":
        Image.fromarray(b_rgb).save(out_path)
    else:
        Image.fromarray(b_rgb).save(out_path, quality=args.quality)

    # Report
    report = {
        "version": __version__,
        "image": str(img_path),
        "output": str(out_path),
        "from": from_text,
        "to": to_text,
        "auto_locate": args.auto,
        "approx_bbox": dataclasses.asdict(approx),
        "refined_bbox": dataclasses.asdict(refined),
        "target_bbox": dataclasses.asdict(target),
        "character_boxes": [dataclasses.asdict(b) for b in digit_boxes],
        "diff": compute_diff(a_rgb, np.array(Image.open(out_path).convert("RGB"))),
        "output_bbox": dataclasses.asdict(output_box),
    }

    if args.verify:
        report["verification"] = verify_saved(out_path, output_box, to_text)

    if args.report:
        rp = Path(args.report).expanduser()
        rp.parent.mkdir(parents=True, exist_ok=True)
        # A newly created output may now alias the report on this volume.
        require_distinct_paths(paths)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Always print summary to stdout
    print(json.dumps(report, ensure_ascii=False, indent=2))

    return int(args.verify and not report["verification"]["passed"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        pass

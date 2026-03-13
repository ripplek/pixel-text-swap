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
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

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
    if len(spans) > n:
        spans = sorted(spans, key=lambda s: (s[1] - s[0]), reverse=True)[:n]
        return sorted(spans, key=lambda s: s[0])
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

def blit_glyph(src_rgb: np.ndarray, dst_rgb: np.ndarray, thresh: float = 18.0) -> np.ndarray:
    """Overlay source glyph ink onto destination, aligning by centroid.

    Handles ±1-2px width differences from rounding without resizing.
    """
    out = dst_rgb.copy()
    sm = _ink_mask(src_rgb, thresh=thresh)
    dm = _ink_mask(dst_rgb, thresh=thresh)

    if not sm.any():
        return out

    sy, sx = np.where(sm)
    sx0, sx1 = int(sx.min()), int(sx.max()) + 1
    sy0, sy1 = int(sy.min()), int(sy.max()) + 1

    if dm.any():
        dy, dx = np.where(dm)
        dx0, dx1 = int(dx.min()), int(dx.max()) + 1
        dy0, dy1 = int(dy.min()), int(dy.max()) + 1
    else:
        dx0, dx1 = 0, dst_rgb.shape[1]
        dy0, dy1 = 0, dst_rgb.shape[0]

    tx = int(round((dx0 + dx1) / 2.0 - (sx0 + sx1) / 2.0))
    ty = int(round((dy0 + dy1) / 2.0 - (sy0 + sy1) / 2.0))

    # Erase old destination ink
    bg_dst = _median_border_rgb(dst_rgb, border=2).astype(np.uint8)
    out[dm] = bg_dst

    # Paste source ink at translated position
    H, W = dst_rgb.shape[:2]
    ysp = sy + ty
    xsp = sx + tx
    inside = (xsp >= 0) & (xsp < W) & (ysp >= 0) & (ysp < H)

    out[ysp[inside], xsp[inside], :] = src_rgb[sy[inside], sx[inside], :]
    return out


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
    ap.add_argument("--to", dest="to_text", required=True, help="Replacement text (same length)")
    ap.add_argument("--out", required=True, help="Output image path")

    loc = ap.add_mutually_exclusive_group()
    loc.add_argument("--bbox", help='Bounding box of the source text: "x,y,w,h"')
    loc.add_argument("--auto", action="store_true", help="Auto-locate text via OCR (macOS only)")

    ap.add_argument("--auto-index", type=int, default=0, help="When multiple OCR matches, use the Nth (default: 0)")
    ap.add_argument("--sample", action="append", default=[], help='External character sample: "C:x,y,w,h" (repeatable)')
    ap.add_argument("--split", choices=["equal", "mask"], default="equal", help="Segmentation strategy (default: equal)")
    ap.add_argument("--refine-pad", type=int, default=12, help="Bbox refinement padding in pixels (default: 12)")
    ap.add_argument("--refine-thresh", type=float, default=18.0, help="Ink detection threshold (default: 18.0)")
    ap.add_argument("--seg-thresh", type=float, default=18.0, help="Segmentation threshold for --split mask")
    ap.add_argument("--target-pad", type=int, default=2, help="Extra bbox padding after refinement (default: 2)")
    ap.add_argument("--digit-pad-x", type=int, default=0, help="Extra horizontal padding per character cell")
    ap.add_argument("--report", default="", help="Save detailed JSON report to file")
    ap.add_argument("--quality", type=int, default=95, help="JPEG output quality 1-100 (default: 95)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = ap.parse_args()

    from_text = str(args.from_text)
    to_text = str(args.to_text)

    if len(from_text) != len(to_text):
        raise SystemExit(
            f"--from and --to must have the same length.\n"
            f"  --from \"{from_text}\" ({len(from_text)} chars)\n"
            f"  --to   \"{to_text}\" ({len(to_text)} chars)"
        )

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

    region = a_rgb[target.y : target.y2, target.x : target.x2, :]

    # Segment into character cells
    n = len(from_text)
    if args.split == "mask":
        spans = segment_digit_columns(region, n=n, bg_thresh=args.seg_thresh)
        if not spans:
            spans = equal_split_spans(target.w, n)
    else:
        spans = equal_split_spans(target.w, n)

    # Build per-character bboxes in full image coordinates
    digit_boxes: List[BBox] = []
    for x0, x1 in spans:
        xx0 = max(0, target.x + x0 - args.digit_pad_x)
        xx1 = min(W, target.x + x1 + args.digit_pad_x)
        digit_boxes.append(BBox(xx0, target.y, xx1 - xx0, target.h).clamp(W, H))

    # Capture original patches BEFORE editing
    patches: List[np.ndarray] = [a_rgb[b.y : b.y2, b.x : b.x2, :].copy() for b in digit_boxes]

    # Parse external samples
    sample_map = parse_samples(args.sample)
    sample_patches: Dict[str, np.ndarray] = {}
    for d, bb in sample_map.items():
        bb = bb.clamp(W, H)
        sample_patches[d] = a_rgb[bb.y : bb.y2, bb.x : bb.x2, :].copy()

    # Perform character-by-character swap
    b_rgb = a_rgb.copy()
    for i, (fch, tch) in enumerate(zip(from_text, to_text)):
        if fch == tch:
            continue

        # Try to find the target character within the source text
        src_idx = None
        for j, c in enumerate(from_text):
            if c == tch:
                src_idx = j
                break

        if src_idx is not None:
            src_patch = patches[src_idx]
            dst_box = digit_boxes[i]
            dst_patch = b_rgb[dst_box.y : dst_box.y2, dst_box.x : dst_box.x2, :].copy()

            if src_patch.shape == dst_patch.shape:
                new_patch = src_patch
            else:
                if src_patch.shape[0] != dst_patch.shape[0] or abs(src_patch.shape[1] - dst_patch.shape[1]) > 6:
                    raise SystemExit(
                        f"Patch size mismatch for '{tch}': src {src_patch.shape[1]}x{src_patch.shape[0]} "
                        f"vs dst {dst_patch.shape[1]}x{dst_patch.shape[0]}.\n"
                        "Try: tighter --bbox, or --split mask."
                    )
                new_patch = blit_glyph(src_patch, dst_patch, thresh=args.seg_thresh)

            b_rgb[dst_box.y : dst_box.y2, dst_box.x : dst_box.x2, :] = new_patch
            continue

        # Fallback: use external sample
        if tch in sample_patches:
            dst_box = digit_boxes[i]
            sp = sample_patches[tch]
            dst_patch = b_rgb[dst_box.y : dst_box.y2, dst_box.x : dst_box.x2, :]
            if sp.shape[0] != dst_patch.shape[0] or sp.shape[1] != dst_patch.shape[1]:
                if abs(sp.shape[0] - dst_patch.shape[0]) <= 6 and abs(sp.shape[1] - dst_patch.shape[1]) <= 6:
                    new_patch = blit_glyph(sp, dst_patch.copy(), thresh=args.seg_thresh)
                    b_rgb[dst_box.y : dst_box.y2, dst_box.x : dst_box.x2, :] = new_patch
                else:
                    raise SystemExit(
                        f"Sample for '{tch}': {sp.shape[1]}x{sp.shape[0]} vs target {dst_patch.shape[1]}x{dst_patch.shape[0]}.\n"
                        "Provide a sample bbox matching the same font size."
                    )
            else:
                b_rgb[dst_box.y : dst_box.y2, dst_box.x : dst_box.x2, :] = sp
            continue

        raise SystemExit(
            f"No source for character '{tch}'. It must appear in --from, or provide --sample '{tch}:x,y,w,h'."
        )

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
        "diff": compute_diff(a_rgb, b_rgb),
    }

    if args.report:
        rp = Path(args.report).expanduser()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Always print summary to stdout
    diff = report["diff"]
    print(json.dumps(report, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        pass

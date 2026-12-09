# pixel-text-swap

**Pixel-perfect text replacement in screenshots — no AI generation, no font rendering, just pure pixel copying.**

Replace digits, prices, dates, scores, or any text in UI screenshots by copying existing glyph pixels from the same image. The result is indistinguishable from the original because it *is* the original — just rearranged.

<p align="center">
  <img src="examples/demo.png" alt="Before and After" width="600">
</p>

## How It Works

1. **OCR Locate** — Uses macOS Vision Framework to find the exact pixel position of the target text (~200ms)
2. **Pixel Swap** — Splits the text region into character cells, then copies pixel patches from source characters to target positions
3. **No generation** — Every pixel in the output comes from the original image. No font rendering, no AI inpainting, no style transfer.

This means the replacement preserves:
- ✅ Exact font face and weight
- ✅ Anti-aliasing and subpixel rendering
- ✅ Text color and opacity
- ✅ Background texture and gradients
- ✅ Retina/@2x/@3x scaling

## Use Cases

- 📱 **UI mockups** — Quickly iterate on different numbers without re-rendering
- 🧪 **Testing** — Generate test screenshots with various values
- 📊 **Presentations** — Adjust figures in demo screenshots
- 🎮 **Game screenshots** — Modify scores, stats, currencies
- 🛒 **E-commerce** — Preview price changes in product screenshots

## Requirements

- **macOS** (for the OCR locator — uses Apple Vision Framework)
- **Python 3.11+** with `pillow` (>= 13.0.0) and `numpy` (>= 1.22); see `requirements.txt`
- **Swift compiler** (pre-installed on macOS with Xcode CLI Tools)

## Installation

```bash
git clone https://github.com/nicekun/pixel-text-swap.git
cd pixel-text-swap

# Install Python dependencies
pip install -r requirements.txt

# Build the OCR locator (one-time, ~3 seconds)
make build
```

## Quick Start

### One-command mode (recommended)

```bash
# Replace "-130.75" with "-330.75" in a screenshot
python3 pixel_text_swap.py \
  --image screenshot.jpg \
  --from "-130.75" --to "-330.75" \
  --auto \
  --out result.jpg
```

The `--auto` flag uses OCR to automatically find and locate the text — no manual coordinates needed.

### Two-step mode (more control)

```bash
# Step 1: Find text location via OCR (~200ms)
./ocr_locate screenshot.jpg "-130.75"
# Output: {"matches": [{"text": "-130.75", "bbox": [1022, 746, 209, 69], ...}]}

# Step 2: Replace with pixel swap (~500ms)
python3 pixel_text_swap.py \
  --image screenshot.jpg \
  --from "-130.75" --to "-330.75" \
  --bbox "1022,746,209,69" \
  --out result.jpg
```

### When the target character doesn't exist in the source

If you're changing `130` → `930` but there's no `9` in `130`, you need to tell the tool where to find a `9` elsewhere in the image:

```bash
# First, find where a "9" appears (e.g., in "$19.99")
./ocr_locate screenshot.jpg "19.99"
# bbox: [500, 200, 150, 40] — "9" is at index 1, so its bbox ≈ [530, 200, 30, 40]

# Then provide it as a sample
python3 pixel_text_swap.py \
  --image screenshot.jpg \
  --from "130" --to "930" \
  --bbox "100,200,90,40" \
  --sample "9:530,200,30,40" \
  --out result.jpg
```

### List all text in an image

```bash
./ocr_locate screenshot.jpg --all
```

## CLI Reference

### `pixel_text_swap.py`

```
Required:
  --image PATH          Input image
  --from TEXT            Original text to find/replace
  --to TEXT              Replacement text (right-aligned when length changes)
  --out PATH             Output image path

Location (one of):
  --bbox "x,y,w,h"      Manual bounding box of the source text
  --auto                 Auto-locate via OCR (requires ocr_locate binary)
  --auto-index N         When multiple matches, use the Nth one (default: 0)

Optional:
  --sample "C:x,y,w,h"  External character sample bbox (repeatable)
  --split auto|equal|mask  Prefer ink runs by default; equal-cell fallback for equal length
  --verify               Compare saved-image OCR to --to (PSM 7 and 13); internal spaces count, leading/trailing spaces are rejected
  --refine-pad N         Bbox refinement padding (default: 12)
  --refine-thresh N      Ink detection threshold (default: 18.0)
  --target-pad N         Extra padding after refinement (default: 2)
  --report PATH          Save JSON report
  --quality N            JPEG quality 1-100 (default: 95)
```

### `ocr_locate`

```
Usage:
  ocr_locate <image> <search_text>    Find text and return bbox
  ocr_locate <image> --all            List all recognized text

Output: JSON to stdout
  - matches[].bbox: [x, y, width, height] in pixels
  - matches[].confidence: 0.0 - 1.0
  - matches[].text: recognized text
  - image_size: [width, height]
  - elapsed_ms: OCR time in milliseconds
```

## How the Pixel Swap Works

```
Original image:  "-130.75"
                  ─┬┬┬┬┬┬┬
                   │││││││
Target:          "-330.75"
                  ─┬┬┬┬┬┬┬
                   │││││││
                   │└─ "1" replaced with "3" (pixels copied from within the image)
                   │   All other characters: identical (skipped)
```

The algorithm:

1. **Refine bbox** — Expand the approximate OCR bbox slightly, then tighten it to the actual ink pixels using color difference from the border (background detection)
2. **Split into cells** — Prefer separate ink runs; reflow requires exactly one per source character
3. **Find source patches** — For each character that differs between `--from` and `--to`:
   - First, look for that character elsewhere in `--from` (e.g., changing `138` → `338`: the `3` already exists at position 2)
   - If not found, use an external `--sample`
4. **Blit glyph** — Erase old ink against the estimated background and copy only masked glyph pixels

## Supported Characters

`0-9`, `-`, `.`, `,`, `¥`, `$`, `€`, `£`, `₽`, space

Equal-length edits skip unchanged slots. For a length change, the new line is laid out from the original right ink edge using the measured glyph widths and median gap. Use PNG for lossless output.

## Limitations

- **macOS only** for automatic location (the pixel swap itself is cross-platform Python)
- **Reflow** requires separately visible glyphs, no spaces, and enough empty space on the left. On noisy JPEGs, adjust both `--refine-thresh` and `--seg-thresh`.
- **Needs glyph samples** — the target character must exist somewhere in the image
- **Best with tabular/monospaced digits** — proportional fonts may need `--split mask`
- **Single-line text only** — doesn't handle line-wrapped text

## Project Structure

```
pixel-text-swap/
├── pixel_text_swap.py    # Main swap engine (Python)
├── ocr_locate.swift      # macOS Vision OCR locator (Swift)
├── Makefile              # Build the OCR binary
├── requirements.txt      # Python dependencies
└── examples/             # Example images and usage
```

## Contributing

Issues and PRs welcome! Some ideas:

- [ ] Linux OCR backend (Tesseract fallback)
- [ ] Variable-width character segmentation improvements
- [ ] Batch mode for multiple replacements
- [ ] GUI/web interface
- [ ] Support for different-length replacements (insert/delete characters)

## License

MIT — see [LICENSE](LICENSE)

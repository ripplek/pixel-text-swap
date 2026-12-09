import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class ReplacementTests(unittest.TestCase):
    def check_amount(self, source, replacement):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img = Image.new("RGB", (320, 100), "white")
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default(size=24)
            draw.rectangle((0, 48, 319, 99), fill="#efecea")
            draw.text((96, 4), source, fill="black", font=font)
            args = []
            for i, ch in enumerate(sorted(set(replacement) - set(source))):
                x = 50 * i + 4
                draw.text((x, 52), ch, fill="black", font=font)
                args.extend(["--sample", f"{ch}:{x-2},49,24,36"])
            img.save(folder / "in.png")
            cmd = [sys.executable, os.environ.get("SWAP_CLI", "pixel_text_swap.py"),
                   "--image", str(folder / "in.png"), "--out", str(folder / "out.png"),
                   "--bbox", "94,2,125,34", "--split", "mask",
                   "--from=" + source, "--to=" + replacement, *args]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            before = np.array(img)[:40]
            after = np.array(Image.open(folder / "out.png"))[:40]
            old_x = np.where(before[:, :, 0] < 128)[1]
            new_x = np.where(after[:, :, 0] < 128)[1]
            self.assertEqual(old_x.max(), new_x.max())
            self.assertFalse(np.any(np.all(after == [239, 236, 234], axis=2)))
            self.assertFalse(np.array_equal(before, after))
            if len(source) != len(replacement):
                self.assertLess(new_x.min(), old_x.min())
            else:
                columns = np.any(before[:, :, 0] < 250, axis=0)
                starts = np.flatnonzero(columns & ~np.roll(columns, 1))
                self.assertEqual(len(starts), len(source))
                np.testing.assert_array_equal(after[:, starts[-3]:], before[:, starts[-3]:])

    def test_hard_link_collisions_leave_all_files_untouched(self):
        for first, second in (("in.png", "out.png"), ("in.png", "report.json"),
                              ("out.png", "report.json")):
            with self.subTest(pair=(first, second)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "in.png"
                img = Image.new("RGB", (80, 40), "white")
                ImageDraw.Draw(img).text((5, 4), "12", fill="black",
                                         font=ImageFont.load_default(size=24))
                img.save(source)
                if first != source.name:
                    (root / first).write_bytes(b"existing output")
                os.link(root / first, root / second)
                before = {p.name: p.read_bytes() for p in root.iterdir()}
                run = subprocess.run(
                    [sys.executable, os.environ.get("SWAP_CLI", "pixel_text_swap.py"),
                     "--image", str(source), "--out", str(root / "out.png"),
                     "--report", str(root / "report.json"), "--bbox", "2,2,55,32",
                     "--from", "12", "--to", "21"], capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("must be distinct", run.stderr)
                self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract is required for OCR")
    def test_verify_palette_gif(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = Image.new("RGB", (220, 80), "white")
            ImageDraw.Draw(img).text((12, 8), "12345", fill="black",
                                     font=ImageFont.load_default(size=42))
            img.save(root / "in.png")
            run = subprocess.run(
                [sys.executable, os.environ.get("SWAP_CLI", "pixel_text_swap.py"),
                 "--image", str(root / "in.png"), "--out", str(root / "out.gif"),
                 "--bbox", "8,4,170,65", "--from", "12345", "--to", "12345",
                 "--verify"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr or run.stdout)
            with Image.open(root / "out.gif") as saved:
                self.assertEqual(saved.mode, "P")
            self.assertEqual(json.loads(run.stdout)["verification"]["observed"],
                             {"7": "12345", "13": "12345"})

    def run_text(self, root, text, *options):
        img = Image.new("RGB", (240, 80), "white")
        ImageDraw.Draw(img).text((12, 8), text, fill="black",
                                 font=ImageFont.load_default(size=42))
        img.save(root / "in.png")
        return subprocess.run(
            [sys.executable, os.environ.get("SWAP_CLI", "pixel_text_swap.py"),
             "--image", str(root / "in.png"), "--out", str(root / "out.png"),
             "--bbox", "8,4,210,65", "--from", text, "--to", text, *options],
            capture_output=True, text=True)

    def test_new_case_variant_destinations_follow_volume_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "probe").touch()
            aliases = (root / "PROBE").exists()
            run = self.run_text(root, "12345", "--report", str(root / "OUT.PNG"))
            if aliases:
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("must be distinct", run.stderr)
            else:
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads((root / "OUT.PNG").read_text())["to"], "12345")
            with Image.open(root / "out.png") as saved:
                self.assertEqual(saved.format, "PNG")
                saved.verify()

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract is required for OCR")
    def test_verify_internal_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_text(Path(tmp), "12 345", "--verify")
            self.assertEqual(run.returncode, 0, run.stderr or run.stdout)
            self.assertEqual(json.loads(run.stdout)["verification"]["observed"],
                             {"7": "12 345", "13": "12 345"})

    def test_verify_rejects_edge_spaces_before_writing(self):
        for text in (" 1234", "1234 "):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.run_text(root, text, "--verify", "--report", str(root / "r.json"))
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("leading or trailing spaces", run.stderr)
                self.assertFalse((root / "out.png").exists())
                self.assertFalse((root / "r.json").exists())

    def test_right_aligned_growth(self):
        self.check_amount("-83.00", "-127.30")

    def test_unchanged_suffix(self):
        self.check_amount("-495.00", "-520.00")


if __name__ == "__main__":
    unittest.main()

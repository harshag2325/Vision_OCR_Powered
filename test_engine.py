import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw

from engine import extract, passages, InputError


def read(path):
    return extract(path, lambda *args, **kwargs: None)


class TestEngine(unittest.TestCase):
    def test_sampling(self):
        for n in (1, 509, 510, 511, 6120, 6121, 40000):
            ids = list(range(n))
            parts, total = passages(ids)
            self.assertEqual(len(parts), min(12, total))
            self.assertEqual(parts[0][1][0], 0)
            self.assertEqual(parts[-1][1][-1], n - 1)
            self.assertTrue(all(0 < len(x) <= 510 for _, x in parts))
            if total <= 12:
                self.assertEqual([i for _, part in parts for i in part], ids)

    def test_plain_text(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.txt"
            path.write_text("Hello world", encoding="utf-8")
            self.assertEqual(read(path)[0], "Hello world")
            path.write_text(" ")
            with self.assertRaises(InputError):
                read(path)

    def test_ocr(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Image.new("RGB", (1000, 220), "white")
            ImageDraw.Draw(image).text((30, 65), "The quick brown fox jumps.", fill="black",
                                       font=ImageFont.load_default(size=55))
            for ext in ("png", "pdf"):
                path = Path(folder) / ("test." + ext)
                image.save(path)
                self.assertIn("brown fox", read(path)[0].lower())


if __name__ == "__main__":
    unittest.main()

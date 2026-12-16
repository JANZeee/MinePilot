"""Small, fully offline checks against CLIP vocabulary and real local weights."""

import unittest

import numpy as np
from PIL import Image

from minepilot.clip import ClipEncoder, model_path, tokenize


class ClipTests(unittest.TestCase):
    def test_tokenizer(self):
        expected = [49406, 320, 1125, 539, 320, 2368, 49407]
        self.assertEqual(tokenize("A photo of a CAT"), expected)
        self.assertEqual(tokenize(""), [49406, 49407])
        self.assertEqual(len(tokenize("Minesweeper " * 100)), 77)
        self.assertEqual(tokenize("Minesweeper " * 100)[-1], 49407)

    @unittest.skipUnless(model_path().is_file(), "CLIP weights unavailable")
    def test_cross_modal_alignment(self):
        model = ClipEncoder()
        colors = ["red", "blue", "green", "gray"]
        visual = model.encode([Image.new("RGB", (28, 28), c) for c in colors])
        text = model.text([f"a photo of a {c} square" for c in colors])
        for matrix in (visual, text):
            self.assertEqual(matrix.shape, (4, 512))
            self.assertEqual(matrix.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal((visual @ text.T).argmax(axis=1), np.arange(4))
        self.assertEqual(model.encode([]).shape, (0, 512))
        self.assertEqual(model.text([]).shape, (0, 512))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
import numpy as np

from src.core.postprocessor import (
    compute_line_typography,
    disambiguate_character,
    disambiguate_line_context,
)
from src.core.preprocessor import ImagePreprocessor
from src.engines.hog_knn import HogKnnOCR


class TestPostprocessorAndDisambiguation(unittest.TestCase):
    """Tests for o/O/0, small/big case disambiguation, polarity handling, and O-ring segmentation."""

    def test_all_caps_line_preserves_uppercase_homoglyphs(self):
        # Uniform-height all-caps line like "OCR TEST" / "SHORT PAGE"
        bboxes = [(i * 12, 0, 10, 14) for i in range(8)]
        typo = compute_line_typography(bboxes, line_h=14)
        self.assertFalse(typo.has_mixed_case)
        self.assertFalse(typo.has_descenders)

        self.assertEqual(disambiguate_character("C", bboxes[1], typo, is_word_initial=False), "C")
        self.assertEqual(disambiguate_character("S", bboxes[2], typo, is_word_initial=False), "S")
        self.assertEqual(disambiguate_character("P", bboxes[3], typo, is_word_initial=False), "P")
        self.assertEqual(disambiguate_line_context("SHoRT PAGF"), "SHORT PAGF")

    def test_mixed_case_o_O_0_disambiguation(self):
        # Mixed-case line: cap height = 16 (y=0), x-height = 10 (y=6)
        bboxes = [
            (0, 0, 13, 16),   # 'O' cap
            (15, 6, 9, 10),   # 'o' x-height
            (26, 0, 9, 16),   # '0' narrow cap
            (37, 13, 3, 3),   # '.' baseline dot
        ]
        typo = compute_line_typography(bboxes, line_h=16)
        self.assertTrue(typo.has_mixed_case)

        self.assertEqual(disambiguate_character("o", bboxes[0], typo, is_word_initial=True), "O")
        self.assertEqual(disambiguate_character("O", bboxes[1], typo, is_word_initial=False), "o")
        self.assertEqual(disambiguate_character("0", bboxes[1], typo, is_word_initial=False), "o")
        self.assertEqual(disambiguate_character("o", bboxes[2], typo, is_word_initial=True), "0")
        self.assertEqual(disambiguate_character("o", bboxes[3], typo, is_word_initial=False), ".")

    def test_context_disambiguation_o_O_0_and_1_l_I(self):
        self.assertEqual(disambiguate_line_context("2O48 and 2o26"), "2048 and 2026")
        self.assertEqual(disambiguate_line_context("d0cument fr0m 0ccupy"), "document from occupy")
        self.assertEqual(disambiguate_line_context("PL-2026-AZ-O042"), "PL-2026-AZ-0042")
        self.assertEqual(disambiguate_line_context("wa11 stilI"), "wall still")

    def test_segment_does_not_split_capital_O_ring(self):
        # Create synthetic line with small 'x' (med_w=7, med_h=10) and capital 'O' (w=12, h=14)
        line = np.zeros((16, 40), dtype=np.uint8)
        # small block for 'x'
        line[4:14, 2:9] = 255
        # hollow 'O' ring of width 12, height 14
        line[0:14, 16:28] = 255
        line[2:12, 18:26] = 0
        chars = ImagePreprocessor.segment_characters_and_spaces(line)
        self.assertEqual(len(chars), 2)
        self.assertEqual(chars[1]["bbox"][2], 12)

    def test_hog_knn_predict_glyph_both_polarities(self):
        import cv2

        engine = HogKnnOCR()
        if not engine.is_ready:
            self.skipTest("HOG + k-NN model not loaded")

        # Draw a white 'O' ring on black bg (32x32)
        white_on_black = np.zeros((32, 32), dtype=np.uint8)
        cv2.circle(white_on_black, (16, 16), 11, 255, thickness=4)

        # Invert to black 'O' on white bg (32x32)
        black_on_white = 255 - white_on_black

        pred_wb = engine.predict_glyph(white_on_black)
        pred_bw = engine.predict_glyph(black_on_white)
        self.assertEqual(pred_wb, pred_bw)
        self.assertIn(pred_wb, ("O", "o", "0"))

    def test_evaluate_image_with_path_for_hog_knn(self):
        from pathlib import Path
        from src.core.evaluator import CharacterAccuracyEvaluator

        sample_path = Path(__file__).resolve().parent.parent / "data" / "samples" / "text-sample1.png"
        if not sample_path.exists():
            self.skipTest("text-sample1.png not found")

        engine = HogKnnOCR()
        if not engine.is_ready:
            self.skipTest("HOG + k-NN model not loaded")

        text_from_path = engine.recognize(sample_path)
        self.assertIn("OCR TEST", text_from_path)
        self.assertIn("SHORT PAGE", text_from_path)

        evaluator = CharacterAccuracyEvaluator()
        report = evaluator.evaluate_image(
            engines=[engine],
            image_path=sample_path,
            expected_text="OCR TEST\nSHORT PAGE\n\n12345",
        )
        knn_rep = report.reports[engine.name]
        self.assertEqual(knn_rep.overall_accuracy_percent, 100.0)
        self.assertEqual(knn_rep.absolute_error, 0)

    def test_signs_segmentation_and_recognition(self):
        from PIL import Image, ImageDraw, ImageFont

        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        try:
            font = ImageFont.truetype(font_path, 22)
        except OSError:
            self.skipTest("DejaVuSans.ttf not found")

        img = Image.new("RGB", (320, 60), "white")
        draw = ImageDraw.Draw(img)
        draw.text((10, 15), "A/B 1+2=3 50% e!", fill="black", font=font)

        engine = HogKnnOCR()
        if not engine.is_ready:
            self.skipTest("HOG + k-NN model not loaded")

        out = engine.recognize(np.array(img))
        self.assertIn("A/B", out)
        self.assertIn("=", out)
        self.assertIn("50%", out)
        self.assertIn("!", out)


if __name__ == "__main__":
    unittest.main()

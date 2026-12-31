import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import free_ocr


class LineResolutionTests(unittest.TestCase):
    def test_sloped_lines_are_separated_with_short_last_line(self):
        import main
        page = Image.new("RGB", (900, 370), "white")
        draw = ImageDraw.Draw(page)
        for row in range(6):
            y = 33 + row * 58
            for x in range(650 if row == 5 else 40, 860, 45):
                draw.rectangle((x, y, x + 35, y + 10), fill="black")
                draw.line((x + 18, y - 16, x + 18, y + 16), fill="black", width=4)
        rotated = page.rotate(4, expand=True, fillcolor="white")
        view = main.line_view(rotated)
        bands = main.segment_line_bands(view)
        self.assertEqual(len(bands), 6)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(bands, bands[1:])))
        self.assertLess(main.crop_visual_line(view, bands, 2, 6).height, 90)
        self.assertEqual(main.segment_line_bands(Image.new("RGB", (200, 40), "white")), [])

    def test_mismatch_does_not_project_onto_another_line(self):
        import main
        page = Image.new("RGB", (256, 100))
        blocks = main.align(["سلام عليكم", "صباح الخير"], ["سلام عربي", "صباح النور"])
        with patch("paid_ocr.recheck") as recheck:
            lines = main.resolve_lines(page, [(0, 50)], blocks)
            recheck.assert_not_called()
        self.assertEqual([line["text"] for line in lines], ["سلام عليكم", "صباح الخير"])
        self.assertEqual(lines[0]["candidates"], ["سلام عليكم", "سلام عربي"])

    def test_recheck_must_keep_agreed_digits_and_return_one_line(self):
        import main
        a, b = "تاريخ ١٩٧٢", "عام ١٩٧٢"
        for text in ["تاريخ ١٩٧٠", "تاريخ ١٩٧٢\nسطر جديد", "كلمات أخرى", ""]:
            self.assertFalse(main._supported_line({"supported": True, "text": text}, a, b))
        self.assertTrue(main._supported_line({"supported": True, "text": a}, a, b))

    def test_merged_line_does_not_duplicate_neighbor_on_failed_recheck(self):
        import main
        lines = ["الصف الأول", "الصف الثاني"]
        blocks = main.align([" ".join(lines)], lines)
        with patch("paid_ocr.recheck", return_value={"supported": False, "text": ""}):
            result = main.resolve_lines(Image.new("RGB", (256, 80)), [(0, 38), (40, 80)], blocks)
        self.assertEqual([row["text"] for row in result], lines)

    def test_digit_conflict_forces_recheck_even_for_high_similarity(self):
        import main
        a = "جرى تحرير العقد في اليوم الثاني من عام ١٩٧٢"
        b = a[:-1] + "٠"
        with patch("paid_ocr.recheck", return_value={"supported": False, "text": ""}) as recheck:
            rows = main.resolve_lines(Image.new("RGB", (250, 40)), [], main.align([a], [b]))
            recheck.assert_called_once()
        self.assertEqual(rows[0]["text"], a)
        self.assertEqual(rows[0]["flag"], "unresolved")


class PagePreprocessingTests(unittest.TestCase):
    def test_methods_preserve_geometry_and_detect_ink(self):
        import main
        import preprocess
        page = Image.new("RGB", (320, 64), "#e8d7bc")
        ImageDraw.Draw(page).line((40, 22, 270, 36), fill="#213886", width=3)
        outputs = set()
        for method in preprocess.OCR_METHODS:
            result = main.preprocess_for_ocr(page, method)
            self.assertEqual(result.metadata["method"], method)
            self.assertEqual(result.binary.shape, result.image.size[::-1])
            self.assertTrue(result.binary.any())
            self.assertEqual(result.image.size, (1600, 320))
            outputs.add(result.image.tobytes())
        self.assertEqual(len(outputs), 3)
        with self.assertRaises(ValueError):
            main.preprocess_for_ocr(page, "invalid")

    def test_document_uses_selected_method_and_invalidates_other_cached_modes(self):
        import main
        import paid_ocr
        from convert import DocumentPart
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "test.pdf"
            path.touch()
            parts = [DocumentPart("text", "text", "page 1", 1),
                     DocumentPart("image", Image.new("RGB", (90, 24), "white"), "page 2", 2)]
            with patch.object(main, "LOG_DIR", root / "log"), patch.object(main, "OUTPUT_DIR", root / "out"), \
                 patch.object(main.convert, "load_document", return_value=parts), \
                 patch.object(paid_ocr, "classify_document", return_value={"type": "handwritten", "confidence": 1}), \
                 patch.object(paid_ocr, "ocr", return_value=["abc"]), patch.object(main, "AUDIT_RATE", 0):
                out = main.process_input(str(path), use_evolution=False, preprocess_method="color")
                self.assertIn("text", out.read_text(encoding="utf8"))
                report = next((root / "log").rglob("part_0002.final.json"))
                self.assertEqual(json.loads(report.read_text(encoding="utf8"))["preprocessing"]["method"], "color")
                self.assertEqual(main.find_cached_ocr_output(str(path), preprocess_method="color"), out)
                self.assertIsNone(main.find_cached_ocr_output(str(path), preprocess_method="paper"))


class LowMemoryLoaderTests(unittest.TestCase):
    def test_gguf_reads_assistant_file_and_never_cli_banner(self):
        import main
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "conversion.json").write_text(json.dumps({"merged": True, "adapter_sha256": "a" * 64}))
            for name in ("nuqta.gguf", "mmproj.gguf"):
                (root / name).write_bytes(b"GGUFfixture")
            def run(command, **kwargs):
                self.assertEqual(command[command.index("--reasoning") + 1], "off")
                response = Path(command[command.index("--output-file") + 1])
                response.write_text("User:\nOCR prompt\n\nAssistant:\nنص مقروء\n\n", encoding="utf-8")
                return subprocess.CompletedProcess(command, 0, "CLI banner /exit build info", "")
            with patch.object(main, "segment_line_bands", return_value=[]), patch("free_ocr.subprocess.run", side_effect=run):
                result = free_ocr._recognize_nuqta_gguf(Image.new("RGB", (256, 64), "white"), root)
            self.assertEqual(result.lines, ["نص مقروء"])
            self.assertIsNone(result.error)

    def test_nuqta_failure_preserves_crnn_without_claiming_agreement(self):
        import main
        import paid_ocr
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "snippet.png"
            Image.new("RGB", (256, 64), "white").save(image)
            with patch.object(paid_ocr, "ACTIVE_MODEL_PROFILE", "free"), \
                 patch.object(paid_ocr, "classify_document", side_effect=paid_ocr.RemoteOCRUnavailable("offline")), \
                 patch.object(free_ocr, "recognize_crnn", return_value=free_ocr.LocalOCRResult("CRNN", ["نص"], 0)) as crnn, \
                 patch.object(free_ocr, "recognize_finetuned_nuqta", return_value=free_ocr.NuqtaResult("Nuqta", [], 0, error="empty")) as nuqta:
                output = main.process(str(image), log_dir=root / "log", output_path=root / "final.txt")
            self.assertIs(crnn.call_args.args[0], nuqta.call_args.args[0])
            self.assertGreater(crnn.call_args.args[0].width, 256)
            self.assertEqual(output.read_text(encoding="utf-8"), "نص")
            report = json.loads((root / "log" / "snippet.final.json").read_text(encoding="utf-8"))
            self.assertEqual(report["local_nuqta"]["error"], "empty")
            self.assertEqual(report["lines"][0]["flag"], "local_unverified")

    @patch.dict(os.environ, {"NUQTA_RUNTIME": "gguf", "CRNN_CHILD": ""})
    @patch("free_ocr._load_model")
    @patch("free_ocr.subprocess.run", return_value=subprocess.CompletedProcess([], -9, "", ""))
    def test_crnn_child_oom_does_not_load_torch_in_job_process(self, run, load):
        result = free_ocr.recognize_crnn(Image.new("RGB", (64, 32), "white"))
        self.assertEqual(result.lines, [])
        self.assertIn("exited -9", result.error)
        load.assert_not_called()
        self.assertEqual(run.call_args.kwargs["env"]["CRNN_CHILD"], "1")


class NuqtaLoopGuardTests(unittest.TestCase):
    def test_keeps_normal_output(self):
        text = "السطر الأول\nالسطر الثاني"
        self.assertEqual(free_ocr._truncate_repetition_loop(text), (text, False))

    def test_discards_contaminated_character_loop_line(self):
        text = "السطر الأول\nالسطر الثاني\nالمبلغ ٦٥٠" + "٠" * 20
        self.assertEqual(
            free_ocr._truncate_repetition_loop(text),
            ("السطر الأول\nالسطر الثاني", True),
        )

    def test_discards_repeated_phrase_line(self):
        text = "نص صالح\n" + "كلمة " * 12
        self.assertEqual(free_ocr._truncate_repetition_loop(text), ("نص صالح", True))

    def test_discards_repeated_complete_lines_after_first_copy(self):
        text = "مقدمة\nسطر مكرر\nسطر مكرر\nسطر مكرر\nسطر مكرر"
        self.assertEqual(
            free_ocr._truncate_repetition_loop(text),
            ("مقدمة\nسطر مكرر", True),
        )


if __name__ == "__main__":
    unittest.main()

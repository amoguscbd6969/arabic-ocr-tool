import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import free_ocr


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
                 patch.object(free_ocr, "recognize_crnn", return_value=free_ocr.LocalOCRResult("CRNN", ["نص"], 0)), \
                 patch.object(free_ocr, "recognize_finetuned_nuqta", return_value=free_ocr.NuqtaResult("Nuqta", [], 0, error="empty")):
                output = main.process(str(image), log_dir=root / "log", output_path=root / "final.txt")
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

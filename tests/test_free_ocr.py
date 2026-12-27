import unittest

import free_ocr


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

#!/usr/bin/env python3
"""Gretel 成对标记翻译与 span 重建的纯 CPU 测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gretel_finance_zh import (
    SpanError,
    contains_chinese,
    normalize_model_output,
    protect_pii_spans,
    restore_translated_pii,
    validate_non_pii_numbers,
)


class GretelFinanceZhTest(unittest.TestCase):
    def test_translation_and_reversed_entities(self):
        text = "Alice paid Acme 20 USD on 2025-01-02."
        spans = [
            {"start": 0, "end": 5, "label": "name"},
            {"start": 11, "end": 15, "label": "company"},
            {"start": 26, "end": 36, "label": "date"},
        ]
        protected = protect_pii_spans(text, spans)
        self.assertIn("[[P0]]Alice[[/P0]]", protected.text)
        translated = ("[[P2]]2025年1月2日[[/P2]]，[[P0]]爱丽丝[[/P0]]"
                      "向[[P1]]Acme公司[[/P1]]支付了20美元。")
        restored, new_spans = restore_translated_pii(translated, protected.mapping, protected.keep_mapping)
        self.assertEqual([s["label"] for s in new_spans], ["date", "name", "company"])
        self.assertEqual([s["value"] for s in new_spans], ["2025年1月2日", "爱丽丝", "Acme公司"])
        for span in new_spans:
            self.assertEqual(restored[span["start"]:span["end"]], span["value"])
        validate_non_pii_numbers(text, protected.mapping, restored, new_spans)

    def test_zero_pii(self):
        protected = protect_pii_spans("No personal information here.", [])
        restored, spans = restore_translated_pii("这里没有个人信息。", protected.mapping, protected.keep_mapping)
        self.assertEqual(restored, "这里没有个人信息。")
        self.assertEqual(spans, [])

    def test_overlap_is_rejected(self):
        spans = [{"start": 0, "end": 5, "label": "name"},
                 {"start": 3, "end": 8, "label": "company"}]
        with self.assertRaises(SpanError):
            protect_pii_spans("Alice Acme", spans)

    def test_missing_duplicate_and_mispaired_markers_are_rejected(self):
        protected = protect_pii_spans("Alice called Bob.", [
            {"start": 0, "end": 5, "label": "name"},
            {"start": 13, "end": 16, "label": "name"},
        ])
        bad_outputs = [
            "[[P0]]爱丽丝[[/P0]]打了电话。",
            "[[P0]]爱丽丝[[/P0]]给[[P1]]鲍勃打电话。",
            "[[P0]]爱丽丝[[P1]]给鲍勃打电话。[[/P1]][[/P0]]",
            "[[P0]]爱丽丝[[/P1]]给[[P1]]鲍勃[[/P0]]打电话。",
        ]
        for translated in bad_outputs:
            with self.subTest(translated=translated), self.assertRaises(SpanError):
                restore_translated_pii(translated, protected.mapping, protected.keep_mapping)

    def test_identifier_must_remain_unchanged(self):
        text = "Email: ali***@example.net"
        protected = protect_pii_spans(text, [{"start": 7, "end": 25, "label": "email"}])
        valid = "邮箱：[[P0]]ali***@example.net[[/P0]]"
        restored, spans = restore_translated_pii(valid, protected.mapping, protected.keep_mapping)
        self.assertEqual(spans[0]["value"], "ali***@example.net")
        invalid = "邮箱：[[P0]]bad***@example.com[[/P0]]"
        with self.assertRaises(SpanError):
            restore_translated_pii(invalid, protected.mapping, protected.keep_mapping)

    def test_repeated_entity_must_be_consistent(self):
        protected = protect_pii_spans("Alice met Alice.", [
            {"start": 0, "end": 5, "label": "name"},
            {"start": 10, "end": 15, "label": "name"},
        ])
        valid = "[[P0]]爱丽丝[[/P0]]遇见了[[P1]]爱丽丝[[/P1]]。"
        restored, spans = restore_translated_pii(valid, protected.mapping, protected.keep_mapping)
        self.assertEqual(spans[0]["value"], spans[1]["value"])
        invalid = "[[P0]]爱丽丝[[/P0]]遇见了[[P1]]陈敏[[/P1]]。"
        with self.assertRaises(SpanError):
            restore_translated_pii(invalid, protected.mapping, protected.keep_mapping)

    def test_xml_tags_and_enum_values_are_protected(self):
        text = "<name>Acme</name><frequency>semiannual</frequency>"
        start = text.index("Acme")
        protected = protect_pii_spans(text, [{"start": start, "end": start + 4, "label": "company"}], "FpML")
        self.assertNotIn("<name>", protected.text)
        self.assertNotIn("semiannual", protected.text)
        translated = protected.text.replace("Acme", "Acme公司")
        restored, spans = restore_translated_pii(translated, protected.mapping, protected.keep_mapping)
        self.assertEqual(restored, "<name>Acme公司</name><frequency>semiannual</frequency>")
        self.assertEqual(spans[0]["value"], "Acme公司")

    def test_mt940_non_pii_content_is_protected(self):
        text = ":61:20220101:USD:123.45:CRED:"
        protected = protect_pii_spans(text, [], "MT940")
        self.assertNotIn("CRED", protected.text)
        restored, spans = restore_translated_pii(protected.text, protected.mapping, protected.keep_mapping)
        self.assertEqual(restored, text)
        self.assertEqual(spans, [])
        self.assertFalse(contains_chinese(restored))

    def test_non_pii_number_change_is_rejected(self):
        text = "Alice paid 20 USD."
        protected = protect_pii_spans(text, [{"start": 0, "end": 5, "label": "name"}])
        translated = "[[P0]]爱丽丝[[/P0]]支付了21美元。"
        restored, spans = restore_translated_pii(translated, protected.mapping, protected.keep_mapping)
        with self.assertRaises(SpanError):
            validate_non_pii_numbers(text, protected.mapping, restored, spans)

    def test_equivalent_number_formatting_is_accepted(self):
        text = "Total 1,000.00 on 01/01/2022"
        protected = protect_pii_spans(text, [])
        translated = "总额为1000，日期为2022年1月1日"
        restored, spans = restore_translated_pii(translated, protected.mapping, protected.keep_mapping)
        validate_non_pii_numbers(text, protected.mapping, restored, spans)
        version = "Version 1.2.3"
        protected_version = protect_pii_spans(version, [])
        restored_version, version_spans = restore_translated_pii(
            protected_version.text, protected_version.mapping, protected_version.keep_mapping)
        validate_non_pii_numbers(version, protected_version.mapping, restored_version, version_spans)

    def test_relative_date_must_stay_inside_markers(self):
        protected = protect_pii_spans("today I can help", [{"start": 0, "end": 5, "label": "date"}])
        valid = "[[P0]]今天[[/P0]]我能帮助你"
        restored, spans = restore_translated_pii(valid, protected.mapping, protected.keep_mapping)
        self.assertEqual(spans[0]["value"], "今天")
        invalid = "[[P0]]我[[/P0]]今天能帮助你"
        with self.assertRaises(SpanError):
            restore_translated_pii(invalid, protected.mapping, protected.keep_mapping)
        identity, identity_spans = restore_translated_pii(
            protected.text, protected.mapping, protected.keep_mapping, validate_temporal=False)
        self.assertEqual(identity, "today I can help")
        self.assertEqual(identity_spans[0]["value"], "today")

    def test_absolute_date_semantics_are_preserved(self):
        text = "1st day of March, 2021"
        protected = protect_pii_spans(text, [{"start": 0, "end": len(text), "label": "date"}])
        valid = "[[P0]]2021年3月1日[[/P0]]"
        restored, spans = restore_translated_pii(valid, protected.mapping, protected.keep_mapping)
        self.assertEqual(spans[0]["value"], "2021年3月1日")
        with self.assertRaises(SpanError):
            restore_translated_pii("[[P0]]2022年3月1日[[/P0]]", protected.mapping, protected.keep_mapping)

    def test_equivalent_24_hour_time_is_accepted(self):
        protected = protect_pii_spans("10:01 PM", [{"start": 0, "end": 8, "label": "time"}])
        restored, spans = restore_translated_pii("[[P0]]22:01[[/P0]]", protected.mapping, protected.keep_mapping)
        self.assertEqual(spans[0]["value"], "22:01")

    def test_markdown_underscore_escape_is_normalized(self):
        self.assertEqual(normalize_model_output("交易ID：ghp\\_abc123"), "交易ID：ghp_abc123")

    def test_chinese_acceptance(self):
        self.assertTrue(contains_chinese("姓名：爱丽丝"))
        self.assertFalse(contains_chinese("Alice only"))


if __name__ == "__main__":
    unittest.main()

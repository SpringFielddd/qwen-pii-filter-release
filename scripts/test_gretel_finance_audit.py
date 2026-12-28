#!/usr/bin/env python3
"""clean 样本语义与结构审计规则的纯 CPU 测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_gretel_finance_zh import audit_record, check_chinese_amounts, parse_chinese_integer


def item(index, label, value, start=None, end=None):
    start = 0 if start is None else start
    end = start + len(value) if end is None else end
    return {"index": index, "label": label, "value": value,
            "original_start": start, "original_end": end}


def record(text, doc_type="Loan Application"):
    return {"id": "sample", "document_type": doc_type, "text": text}


def trace(source, mapping, raw):
    return {"source_text": source, "mapping": mapping, "raw_translation": raw}


class GretelFinanceAuditTest(unittest.TestCase):
    def test_chinese_integer_parser(self):
        expected = {"十": 10, "十五": 15, "一百零五": 105, "一千零一十": 1010,
                    "十万": 100000, "一百零一万零一": 1010001}
        for text, value in expected.items():
            self.assertEqual(parse_chinese_integer(text), value)

    def test_amount_mismatch_and_equivalent(self):
        self.assertTrue(check_chinese_amounts("金额为一百零一万零一元（USD 100,001.00）"))
        self.assertFalse(check_chinese_amounts("金额为十万美元（USD 100,000.00）"))

    def test_amount_unit_declaration_is_ignored(self):
        self.assertFalse(check_chinese_amounts("截至2022年12月31日（单位：千美元）"))
        self.assertFalse(check_chinese_amounts("截至2022年12月31日，以千美元计"))

    def test_single_character_month_translation_is_accepted(self):
        mapping = [item(0, "date", "Monthly")]
        reasons = audit_record(record("月收入：7500美元"),
                               trace("Monthly Income: $7,500", mapping, "[[P0]]月[[/P0]]"))
        self.assertNotIn("PIPELINE_TEMPORAL_VALUE_MISMATCH", {x["code"] for x in reasons})

    def test_city_translation_is_not_machine_enum(self):
        source = "<businessCenter>NYC</businessCenter>"
        target = "<businessCenter>纽约</businessCenter>"
        reasons = audit_record(record(target, "FpML"), trace(source, [], target))
        self.assertNotIn("PIPELINE_XML_ENUM_CHANGED", {x["code"] for x in reasons})

    def test_currency_code_change_is_rejected(self):
        source = "<currency>USD</currency>"
        target = "<currency>美元</currency>"
        reasons = audit_record(record(target, "FpML"), trace(source, [], target))
        self.assertIn("PIPELINE_XML_ENUM_CHANGED", {x["code"] for x in reasons})

    def test_frequency_translation_mismatch(self):
        mapping = [item(0, "date", "Monthly")]
        reasons = audit_record(record("月收入：7500美元"),
                               trace("Monthly Income: $7,500", mapping, "[[P0]]月收入[[/P0]]"))
        self.assertIn("PIPELINE_TEMPORAL_VALUE_MISMATCH", {x["code"] for x in reasons})

    def test_field_label_is_rejected(self):
        mapping = [item(0, "street_address", "Residential Address")]
        reasons = audit_record(record("居住地址："),
                               trace("Residential Address:", mapping, "[[P0]]居住地址[[/P0]]"))
        self.assertIn("SOURCE_FIELD_LABEL", {x["code"] for x in reasons})

    def test_xml_enum_change_is_rejected(self):
        source = "<name>ABC</name><productType>InterestRateSwap</productType>"
        target = "<name>ABC银行</name><productType>利率互换</productType>"
        mapping = [item(0, "company", "ABC", 6, 9)]
        reasons = audit_record(record(target, "FpML"), trace(source, mapping, target))
        self.assertIn("PIPELINE_XML_ENUM_CHANGED", {x["code"] for x in reasons})

    def test_csv_cross_column_span_is_rejected(self):
        mapping = [item(0, "date", '-08-28","Product')]
        reasons = audit_record(record("x", "CSV"), trace("x", mapping, "[[P0]]-08-28\",\"产品[[/P0]]"))
        self.assertIn("SOURCE_CROSS_COLUMN_SPAN", {x["code"] for x in reasons})

    def test_mixed_date_order_goes_to_review(self):
        mapping = [item(0, "date", "12/05/2023"), item(1, "date", "11/05/2023")]
        raw = "[[P0]]2023年12月5日[[/P0]]\n[[P1]]2023年5月11日[[/P1]]"
        reasons = audit_record(record("日期", "Payment Confirmation"), trace("dates", mapping, raw))
        self.assertIn("AMBIGUOUS_MIXED_DATE_ORDER", {x["code"] for x in reasons})

    def test_year_with_chinese_unit_is_accepted(self):
        mapping = [item(0, "date", "2021")]
        reasons = audit_record(record("2021年"), trace("2021", mapping, "[[P0]]2021年[[/P0]]"))
        self.assertNotIn("PIPELINE_TEMPORAL_NUMBER_CHANGED", {x["code"] for x in reasons})

    def test_account_number_context_mismatch(self):
        source = "My account number is 201756955."
        value = "201756955"
        mapping = [item(0, "bank_routing_number", value, source.index(value), source.index(value) + len(value))]
        reasons = audit_record(record("账号"), trace(source, mapping, "[[P0]]201756955[[/P0]]"))
        self.assertIn("SOURCE_LABEL_CONTEXT_MISMATCH", {x["code"] for x in reasons})


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""金融标签、数据准备和 8 类投影的测试。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pii_labels import (  # noqa: E402
    EIGHT_CLASS_LABELS,
    FINANCIAL_LABELS,
    FINANCIAL_TO_EIGHT,
    MAPPING_FINANCIAL,
    build_label_map,
    detect_scheme,
    project_token_labels_to_eight,
    to_eight_class_mask,
)
from src.pii_eval import evaluate_model  # noqa: E402
from prepare_financial_zh import convert_record, convert_rows  # noqa: E402
from collections import Counter  # noqa: E402


class OneTokenTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def __call__(self, text, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            return {
                "input_ids": torch.tensor([[1, 2, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
                "offset_mapping": torch.tensor([[[0, 0], [0, len(text)], [0, 0]]]),
            }
        return {
            "input_ids": [1, 2, 0],
            "attention_mask": [1, 1, 0],
            "offset_mapping": [[0, 0], [0, len(text)], [0, 0]],
        }


class OneSpanModel:
    def __init__(self, label_id):
        self.label_id = label_id

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        logits = torch.zeros(3, 117)
        logits[:, 0] = 5.0
        logits[1, self.label_id] = 10.0
        return SimpleNamespace(logits=logits.unsqueeze(0))


class FinancialDataTest(unittest.TestCase):
    def test_financial_scheme_and_eight_mapping(self):
        self.assertEqual(len(FINANCIAL_LABELS), 29)
        label2id, _ = build_label_map(FINANCIAL_LABELS)
        self.assertEqual(len(label2id), 117)
        mask = [{"label": "name", "start": 0, "end": 2, "value": "张三"},
                {"label": "company", "start": 3, "end": 6, "value": "公司"},
                {"label": "iban", "start": 7, "end": 11, "value": "AB12"}]
        converted = to_eight_class_mask(mask, "financial")
        self.assertEqual([x["label"] for x in converted], ["private_person", "account_number"])
        self.assertEqual(detect_scheme([mask]), "financial")

    def test_all_financial_mapping_targets_exist(self):
        for raw_label, target in MAPPING_FINANCIAL.items():
            self.assertIn(target, FINANCIAL_LABELS, raw_label)

    def test_token_projection(self):
        _, id2label = build_label_map(FINANCIAL_LABELS)
        label2id, _ = build_label_map(FINANCIAL_LABELS)
        native = [label2id["S-name"], label2id["B-company"], label2id["S-iban"], 0]
        projected = project_token_labels_to_eight(native, id2label)
        expected, _ = build_label_map(EIGHT_CLASS_LABELS)
        self.assertEqual(projected, [expected["S-private_person"], 0,
                                     expected["S-account_number"], 0])

    def test_convert_financial_record(self):
        record = {"id": "f1", "text": "张三的账号是 AB12", "privacy_mask": [
            {"label": "name", "start": 0, "end": 2, "value": "张三"},
            {"label": "bban", "start": 7, "end": 11, "value": "AB12"},
        ]}
        converted = convert_record(record, "financial", Counter())
        self.assertIn("source_text", converted)
        self.assertNotIn("text", converted)
        self.assertEqual(converted["privacy_mask"][0]["label"], "name")
        self.assertEqual(converted["privacy_mask"][1]["label"], "bban")

    def test_convert_general_record(self):
        record = {"id": "g1", "source_text": "Alice works at Acme", "privacy_mask": [
            {"label": "GIVENNAME", "start": 0, "end": 5, "value": "Alice"},
            {"label": "ORGANISATION", "start": 15, "end": 19, "value": "Acme"},
        ]}
        converted = convert_record(record, "general", Counter())
        self.assertEqual([x["label"] for x in converted["privacy_mask"]], ["first_name", "company"])

    def test_invalid_span_is_rejected(self):
        record = {"id": "bad", "text": "abc", "privacy_mask": [
            {"label": "name", "start": 0, "end": 2, "value": "ab"},
            {"label": "company", "start": 1, "end": 3, "value": "bc"},
        ]}
        with self.assertRaises(ValueError):
            convert_record(record, "financial", Counter())

    def test_missing_ids_use_split_namespaces(self):
        rows = [{"text": "Alice", "privacy_mask": []}]
        train, _ = convert_rows(rows, "general", id_prefix="general_train")
        val, _ = convert_rows(rows, "general", id_prefix="general_val")
        self.assertEqual(train[0]["id"], "general_train_0")
        self.assertEqual(val[0]["id"], "general_val_0")
        self.assertNotEqual(train[0]["id"], val[0]["id"])

    def test_end_to_end_projection(self):
        label2id, _ = build_label_map(FINANCIAL_LABELS)
        model = OneSpanModel(label2id["S-name"])
        record = {"source_text": "Alice", "privacy_mask": [
            {"label": "name", "start": 0, "end": 5, "value": "Alice"}
        ]}
        native = evaluate_model(model, OneTokenTokenizer(), [record], "cpu",
                                max_length=8, label_scheme="financial")
        projected = evaluate_model(model, OneTokenTokenizer(), [record], "cpu",
                                   max_length=8, label_scheme="financial", project_to_eight=True)
        self.assertEqual(native["span_level"]["f1"], 1.0)
        self.assertIn("name", native["per_category"])
        self.assertEqual(projected["span_level"]["f1"], 1.0)
        self.assertIn("private_person", projected["per_category"])


if __name__ == "__main__":
    unittest.main()

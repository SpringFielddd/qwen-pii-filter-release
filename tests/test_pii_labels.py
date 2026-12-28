import json
import unittest
import warnings
from pathlib import Path

from src.pii_labels import (
    MAPPING_27_TO_MEDDIES,
    build_label_map,
    char_span_to_token_labels,
    labels_to_char_spans,
)


class FakeTokenizer:
    all_special_ids = []

    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(range(len(self.offsets))),
            "offset_mapping": self.offsets,
        }


class LabelMapTests(unittest.TestCase):
    def setUp(self):
        self.label2id, self.id2label = build_label_map(["X", "Y"])

    def test_single_and_multi_token(self):
        text = "abcdefghij"
        offsets = [(0, 2), (2, 5), (5, 10)]
        _, labels, _ = char_span_to_token_labels(
            text,
            [{"start": 0, "end": 2, "label": "X"},
             {"start": 2, "end": 10, "label": "Y"}],
            FakeTokenizer(offsets), label2id=self.label2id,
        )
        self.assertEqual(labels, [self.label2id["S-X"], self.label2id["B-Y"], self.label2id["E-Y"]])

    def test_same_label_token_conflict_is_merged(self):
        text = "x" * 19 + "Mr.Fatian"
        offsets = [(19, 21), (21, 25), (25, 28)]
        mask = [{"start": 19, "end": 22, "label": "X"},
                {"start": 22, "end": 28, "label": "X"}]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, labels, _ = char_span_to_token_labels(
                text, mask, FakeTokenizer(offsets), label2id=self.label2id)
        self.assertEqual(labels, [self.label2id["B-X"], self.label2id["I-X"], self.label2id["E-X"]])

    def test_mixed_conflict_is_deterministic_and_valid(self):
        text = "abcdef"
        offsets = [(0, 2), (2, 4), (4, 6)]
        x = {"start": 0, "end": 6, "label": "X"}
        y = {"start": 2, "end": 4, "label": "Y"}
        outputs = []
        for mask in ([x, y], [y, x]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, labels, _ = char_span_to_token_labels(
                    text, mask, FakeTokenizer(offsets), label2id=self.label2id)
            outputs.append(labels)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], [self.label2id["B-X"], self.label2id["I-X"], self.label2id["E-X"]])

    def test_special_offset_does_not_swallow_span(self):
        labels = [self.label2id["O"], self.label2id["B-X"], self.label2id["E-X"]]
        spans = labels_to_char_spans(labels, self.id2label, [(0, 0), (0, 5), (0, 0)], "hello")
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["start"], spans[0]["end"], spans[0]["label"]), (0, 5, "X"))

    def test_malformed_offset_is_ignored(self):
        labels = [self.label2id["S-X"]]
        self.assertEqual(labels_to_char_spans(labels, self.id2label, [(0, 99)], "abc"), [])

    def test_duplicate_entities_are_rejected(self):
        with self.assertRaises(ValueError):
            build_label_map(["X", "X"])

    def test_meddies_secret_mapping(self):
        self.assertEqual(MAPPING_27_TO_MEDDIES["PASS"], "secret")
        self.assertEqual(MAPPING_27_TO_MEDDIES["PASSWORD"], "secret")
        self.assertEqual(MAPPING_27_TO_MEDDIES["secret"], "secret")

    def test_examples_have_exact_offsets(self):
        for path in Path("examples").glob("*.jsonl"):
            if path.name.startswith("._"):
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                for span in row["privacy_mask"]:
                    self.assertEqual(span["value"], row["source_text"][span["start"]:span["end"]])


if __name__ == "__main__":
    unittest.main()

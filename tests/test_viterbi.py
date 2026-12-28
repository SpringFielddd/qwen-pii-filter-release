import unittest

import torch

from src.pii_labels import build_label_map
from src.viterbi import ConstrainedViterbiDecoder, TransitionBias


class ViterbiTests(unittest.TestCase):
    def test_single_token_bias_is_applied(self):
        label2id, id2label = build_label_map(["X"])
        decoder = ConstrainedViterbiDecoder(len(label2id), id2label)
        score = decoder._get_bias_score(
            label2id["O"], label2id["S-X"],
            TransitionBias(span_entry=2.0, single_token=3.0),
        )
        self.assertEqual(score, 5.0)

    def test_decode_produces_legal_bioes(self):
        label2id, id2label = build_label_map(["X"])
        decoder = ConstrainedViterbiDecoder(len(label2id), id2label)
        logits = torch.tensor([
            [0.0, 3.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0, 0.0],
        ])
        labels = decoder.decode(logits)
        self.assertEqual(labels, [label2id["B-X"], label2id["E-X"]])

    def test_inference_decoder_uses_checkpoint_label_space(self):
        from src.pii_infer import viterbi_decode

        label2id, id2label = build_label_map(["custom_entity"])
        logits = torch.tensor([
            [0.0, 3.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0, 0.0],
        ])
        spans = viterbi_decode(logits, id2label)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["label"], "custom_entity")


if __name__ == "__main__":
    unittest.main()

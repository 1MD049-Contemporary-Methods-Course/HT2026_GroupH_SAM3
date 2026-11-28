"""Prompt construction and prediction records for SAM3 inference (no model needed)."""
import unittest

import numpy as np
import torch
from pycocotools import mask as mask_utils

from infer.prompts import build_prompt, prompt_text, to_record

ENTRY = {"image_id": 7, "category": "sheep", "exemplar_ann_ids": [11, 12, 13],
         "exemplar_boxes_xyxy": [[0, 0, 10, 10], [20, 0, 30, 10], [0, 20, 5, 25]]}


class PromptTextTest(unittest.TestCase):
    def test_template_and_override(self):
        self.assertEqual(prompt_text("sheep"), "sheep")
        self.assertEqual(prompt_text("sheep", template="a {category}"), "a sheep")
        self.assertEqual(prompt_text("person", overrides={"person": "people"}), "people")


class BuildPromptTest(unittest.TestCase):
    def test_text_only(self):
        p = build_prompt(ENTRY, "sheep", n_pos=0)
        self.assertEqual(p["kwargs"], {"text": "sheep"})
        self.assertEqual(p["prompt_type"], "text")
        self.assertEqual(p["prompt_ann_ids"], [])

    def test_positive_boxes_use_first_k_exemplars(self):
        p = build_prompt(ENTRY, "sheep", n_pos=2)
        self.assertEqual(p["kwargs"]["input_boxes"], [[[0, 0, 10, 10], [20, 0, 30, 10]]])
        self.assertEqual(p["kwargs"]["input_boxes_labels"], [[1, 1]])
        self.assertEqual(p["prompt_type"], "text+2box")
        self.assertEqual(p["prompt_ann_ids"], [11, 12])

    def test_negative_boxes_are_labelled_zero(self):
        p = build_prompt(ENTRY, "sheep", n_pos=1, neg_boxes=[[40, 40, 45, 45]])
        self.assertEqual(p["kwargs"]["input_boxes"], [[[0, 0, 10, 10], [40, 40, 45, 45]]])
        self.assertEqual(p["kwargs"]["input_boxes_labels"], [[1, 0]])
        self.assertEqual(p["prompt_type"], "text+1box+1neg")

    def test_too_many_positive_boxes(self):
        with self.assertRaises(ValueError):
            build_prompt(ENTRY, "sheep", n_pos=4)


class ToRecordTest(unittest.TestCase):
    def test_converts_post_processed_output(self):
        masks = torch.zeros(3, 8, 8, dtype=torch.bool)
        masks[0, :4, :4] = True
        masks[1, 4:, 4:] = True
        result = {"scores": torch.tensor([0.9, 0.3, 0.05]),
                  "boxes": torch.tensor([[0, 0, 4, 4], [4, 4, 8, 8], [0, 0, 1, 1]], dtype=torch.float32),
                  "masks": masks}
        prompt = build_prompt(ENTRY, "sheep", n_pos=1)
        rec = to_record(ENTRY, prompt, result, min_score=0.1)
        self.assertEqual((rec["image_id"], rec["category"], rec["prompt_type"]), (7, "sheep", "text+1box"))
        self.assertEqual(rec["text"], "sheep")
        self.assertEqual(rec["prompt_ann_ids"], [11])
        self.assertEqual(len(rec["instances"]), 2)  # 0.05 dropped
        first = rec["instances"][0]
        self.assertAlmostEqual(first["score"], 0.9, places=5)
        self.assertEqual(first["bbox_xyxy"], [0.0, 0.0, 4.0, 4.0])
        decoded = mask_utils.decode(first["rle"]).astype(bool)
        self.assertTrue(np.array_equal(decoded, masks[0].numpy()))


if __name__ == "__main__":
    unittest.main()

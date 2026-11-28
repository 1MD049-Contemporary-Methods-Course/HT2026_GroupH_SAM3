"""Subset selection on a hand-built COCO index."""
import unittest

from pycocotools.coco import COCO

from data.subset import build_subset


def ann(ann_id, img_id, area, crowd=0):
    return {"id": ann_id, "image_id": img_id, "category_id": 20, "iscrowd": crowd, "area": area,
            "bbox": [area, 0, 2, 3], "segmentation": [[0, 0, 1, 0, 1, 1]]}


def make_coco():
    anns = [ann(1, 1, 10), ann(2, 1, 40), ann(3, 1, 30), ann(4, 1, 20),  # eligible, 4 instances
            ann(5, 2, 10), ann(6, 2, 20),                                # only 2 instances
            ann(7, 3, 10), ann(8, 3, 20), ann(9, 3, 30, crowd=1)]        # has a crowd annotation
    coco = COCO()
    coco.dataset = {"images": [{"id": i, "height": 50, "width": 50, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
                    "categories": [{"id": 20, "name": "sheep"}], "annotations": anns}
    coco.createIndex()
    return coco


class SubsetTest(unittest.TestCase):
    def test_eligibility_rule(self):
        entries = build_subset(make_coco(), ["sheep"], per_category=1, seed=0)
        self.assertEqual([e["image_id"] for e in entries], [1])
        with self.assertRaises(ValueError):
            build_subset(make_coco(), ["sheep"], per_category=2, seed=0)

    def test_exemplars_ranked_by_area(self):
        e = build_subset(make_coco(), ["sheep"], per_category=1, seed=0)[0]
        self.assertEqual(e["exemplar_ann_ids"], [2, 3, 4])
        self.assertEqual(e["exemplar_boxes_xyxy"][0], [40, 0, 42, 3])
        self.assertEqual(e["prompt_ann_id"], 2)
        self.assertEqual(e["prompt_box_xyxy"], [40, 0, 42, 3])


if __name__ == "__main__":
    unittest.main()

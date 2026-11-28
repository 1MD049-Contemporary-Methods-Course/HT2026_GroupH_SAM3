"""Synthetic occlusion: target choice, occluder region and the four occluder kinds."""
import unittest

import numpy as np

from infer.occlude import KINDS, apply_occlusion, choose_target, occluder_region

ENTRY = {"image_id": 7, "category": "sheep", "exemplar_ann_ids": [11, 12, 13]}
ANNS = [{"id": i, "bbox": [0, 0, 10, 10]} for i in (11, 12, 13, 14, 15)]


def textured_image(h=64, w=64):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


class ChooseTargetTest(unittest.TestCase):
    def test_never_the_first_exemplar_and_deterministic(self):
        picks = {choose_target({**ENTRY, "image_id": i}, ANNS, seed=0)["id"] for i in range(50)}
        self.assertNotIn(11, picks)
        self.assertGreater(len(picks), 1)
        self.assertEqual(choose_target(ENTRY, ANNS, seed=0), choose_target(ENTRY, ANNS, seed=0))


class RegionTest(unittest.TestCase):
    def test_covers_left_fraction_of_box(self):
        self.assertEqual(occluder_region([10, 20, 40, 30], ratio=0.5, image_size=(100, 100)), [10, 20, 30, 50])

    def test_clipped_to_image(self):
        self.assertEqual(occluder_region([90.4, 95.2, 20, 10], ratio=1.0, image_size=(100, 100)), [90, 95, 100, 100])


class ApplyOcclusionTest(unittest.TestCase):
    REGION = [8, 16, 40, 48]  # x1, y1, x2, y2

    def inside(self, img):
        x1, y1, x2, y2 = self.REGION
        return img[y1:y2, x1:x2]

    def test_outside_region_unchanged_for_every_kind(self):
        img = textured_image()
        for kind in KINDS:
            out = apply_occlusion(img, self.REGION, kind, seed=0)
            outside = np.ones(img.shape[:2], bool)
            outside[16:48, 8:40] = False
            self.assertTrue(np.array_equal(out[outside], img[outside]), kind)
            self.assertFalse(np.array_equal(self.inside(out), self.inside(img)), kind)

    def test_black(self):
        self.assertEqual(self.inside(apply_occlusion(textured_image(), self.REGION, "black")).max(), 0)

    def test_mosaic_is_blockwise_constant(self):
        out = self.inside(apply_occlusion(textured_image(), self.REGION, "mosaic", block=8))
        block = out[:8, :8].reshape(-1, 3)
        self.assertTrue((block == block[0]).all())

    def test_blur_removes_texture(self):
        img = textured_image()
        out = apply_occlusion(img, self.REGION, "blur")
        self.assertLess(self.inside(out).std(), self.inside(img).std() / 4)

    def test_noise_is_seeded(self):
        img = textured_image()
        a = apply_occlusion(img, self.REGION, "noise", seed=1)
        self.assertTrue(np.array_equal(a, apply_occlusion(img, self.REGION, "noise", seed=1)))
        self.assertFalse(np.array_equal(a, apply_occlusion(img, self.REGION, "noise", seed=2)))

    def test_input_not_modified(self):
        img = textured_image()
        copy = img.copy()
        apply_occlusion(img, self.REGION, "black")
        self.assertTrue(np.array_equal(img, copy))


if __name__ == "__main__":
    unittest.main()

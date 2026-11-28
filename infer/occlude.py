"""Synthetic occlusion of one GT instance per image.

The target is a random GT instance of the entry's category other than the first
box exemplar (seeded per image and category, so every run occludes the same
instance). The occluder is a rectangle over the left `ratio` of the target's
box, full box height. Kinds remove different information:
black (everything), noise (everything, adds clutter), mosaic (texture, keeps
coarse colour), blur (texture and edges, keeps colour and rough shape).
"""
import math
import random

import numpy as np
from PIL import Image, ImageFilter

# "none" changes no pixels: the baseline run that records the same target, unoccluded.
KINDS = ("black", "noise", "mosaic", "blur", "none")


def choose_target(entry, anns, seed):
    """GT annotation to occlude: random, but never the first exemplar."""
    candidates = sorted((a for a in anns if a["id"] != entry["exemplar_ann_ids"][0]), key=lambda a: a["id"])
    return random.Random(f"{seed}-{entry['image_id']}-{entry['category']}").choice(candidates)


def occluder_region(bbox_xywh, ratio, image_size):
    """Integer xyxy rectangle over the left `ratio` of a COCO box, clipped to (height, width)."""
    x, y, w, h = bbox_xywh
    height, width = image_size
    x1, y1 = math.floor(x), math.floor(y)
    return [x1, y1, min(width, x1 + round(w * ratio)), min(height, y1 + round(h))]


def apply_occlusion(image, region, kind, seed=0, block=16, blur_radius=8):
    """Copy of an (H, W, 3) uint8 image with `region` (xyxy) occluded."""
    x1, y1, x2, y2 = region
    out = image.copy()
    patch = out[y1:y2, x1:x2]
    if kind == "none":
        pass
    elif kind == "black":
        patch[:] = 0
    elif kind == "noise":
        patch[:] = np.random.default_rng(seed).integers(0, 256, size=patch.shape, dtype=np.uint8)
    elif kind == "mosaic":
        for by in range(0, patch.shape[0], block):
            for bx in range(0, patch.shape[1], block):
                cell = patch[by:by + block, bx:bx + block]
                cell[:] = cell.reshape(-1, 3).mean(0).round().astype(np.uint8)
    elif kind == "blur":
        patch[:] = np.asarray(Image.fromarray(patch).filter(ImageFilter.GaussianBlur(blur_radius)))
    else:
        raise ValueError(f"unknown occlusion kind {kind!r}, expected one of {KINDS}")
    return out

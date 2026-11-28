"""Build SAM3 processor prompts from subset entries and turn outputs into prediction records."""
from evaluation.metrics import encode_mask


def prompt_text(category, template="{category}", overrides=None):
    """Text prompt for a category: an explicit override, else the template."""
    if overrides and category in overrides:
        return overrides[category]
    return template.format(category=category)


def build_prompt(entry, text, n_pos, neg_boxes=()):
    """Processor kwargs for one entry: text plus the first n_pos exemplar boxes and negative boxes.

    Boxes are pixel xyxy; SAM3 labels positives 1 and negatives 0.
    """
    if n_pos > len(entry["exemplar_boxes_xyxy"]):
        raise ValueError(f"image {entry['image_id']}: {n_pos} positive boxes requested, "
                         f"{len(entry['exemplar_boxes_xyxy'])} exemplars stored")
    pos = entry["exemplar_boxes_xyxy"][:n_pos]
    neg = list(neg_boxes)
    kwargs = {"text": text}
    if pos or neg:
        kwargs["input_boxes"] = [pos + neg]
        kwargs["input_boxes_labels"] = [[1] * len(pos) + [0] * len(neg)]
    prompt_type = "text" + (f"+{n_pos}box" if n_pos else "") + (f"+{len(neg)}neg" if neg else "")
    return {"kwargs": kwargs, "prompt_type": prompt_type,
            "prompt_ann_ids": entry["exemplar_ann_ids"][:n_pos]}


def to_record(entry, prompt, result, min_score):
    """Prediction record (see evaluation/metrics.py) from one post-processed SAM3 result."""
    scores = result["scores"].float().cpu().numpy()
    boxes = result["boxes"].float().cpu().numpy()
    masks = result["masks"].cpu().numpy().astype(bool)
    instances = [{"score": float(s), "bbox_xyxy": [float(v) for v in b], "rle": encode_mask(m)}
                 for s, b, m in zip(scores, boxes, masks) if s >= min_score]
    return {"image_id": entry["image_id"], "category": entry["category"],
            "prompt_type": prompt["prompt_type"], "text": prompt["kwargs"]["text"],
            "prompt_ann_ids": prompt["prompt_ann_ids"], "instances": instances}

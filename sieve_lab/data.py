"""The small data sets bundled with the tutorial (built by tools/build_data.py).

    multi   80 Mantis-Eval multiple-choice questions with 2-4 images (the first two are the deck's
            running examples: "car", split index 6, and "sale", split index 91)
    single  60 POPE yes/no object-hallucination questions, one COCO image each
    coco    24 COCO val2017 images with the mask of one object, for the attention analysis

Set SIEVE_LAB_DATA to use a copy stored elsewhere.
"""
import json
import os

import numpy as np
from PIL import Image

DATA = os.environ.get("SIEVE_LAB_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))


def load(name):
    """A list of dicts. Each item's "images" is a function returning PIL images (loaded on demand)."""
    root = os.path.join(DATA, name)
    items = json.load(open(os.path.join(root, "items.json")))
    for it in items:
        if name == "coco":
            it["load"] = lambda it=it: (Image.open(os.path.join(root, it["image"])).convert("RGB"),
                                        np.array(Image.open(os.path.join(root, it["mask"]))) > 127)
        else:
            paths = [os.path.join(root, p) for p in it["images"]]
            it["load"] = lambda ps=paths: [Image.open(p).convert("RGB") for p in ps]
    return items


def get(name, item_id):
    return next(it for it in load(name) if it["id"] == item_id)

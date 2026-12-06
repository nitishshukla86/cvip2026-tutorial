"""Builds handson/data/ from the full benchmarks (run once by the instructor; students get the result).

  multi/   80 Mantis-Eval multiple-choice questions (2-4 images), seed 0, plus the deck's two running
           examples (split indices 6 "car" and 91 "sale")
  single/  60 POPE questions (20 per split: random, popular, adversarial; half yes, half no), seed 0
  coco/    24 COCO val2017 images with the mask of their largest object (3-60% of the frame), for the
           attention-across-depth analysis

Images are stored as JPEG with the longer side at most 640 px.
"""
import glob, io, json, os, random
import numpy as np, pandas as pd
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
R = "/research/iprobe-shuklan3/MULTI_IMAGE_PRUNING"
HUB = "/research/iprobe-shuklan3/cache/huggingface/hub"

def save(im, path, side=640):
    im = im.convert("RGB"); w, h = im.size; s = side / max(w, h)
    if s < 1: im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im.save(path, quality=88); return os.path.basename(path)

import sys
ONLY = sys.argv[1:]
# ---- multi-image
os.makedirs(f"{OUT}/multi/img", exist_ok=True)
df = pd.read_parquet(glob.glob(f"{HUB}/datasets--TIGER-Lab--Mantis-Eval/snapshots/*/mantis_eval/*.parquet")[0])
mc = [i for i in range(len(df)) if df.iloc[i].question_type == "multi-choice" and 2 <= len(df.iloc[i].images) <= 4]
rng = random.Random(0)
pick = [6, 91] + rng.sample([i for i in mc if i not in (6, 91)], 78)
items = []
for i in pick:
    r = df.iloc[i]
    opts = [str(o).strip().strip("'") for o in r.options]
    letters = [o[1] for o in opts]
    q = r.question.replace("<image>", "").strip()
    q = f"{q}\n" + "\n".join(opts) + "\nAnswer with the option's letter from the given choices directly."
    ims = [save(Image.open(io.BytesIO(im["bytes"])), f"{OUT}/multi/img/m{i:03d}_{k}.jpg") for k, im in enumerate(r.images)]
    items.append(dict(id=f"mantis_{i}", source="Mantis-Eval", split_index=int(i), category=r.category,
                      images=[f"img/{x}" for x in ims], question=q, choices=letters, answer=r.answer.strip()))
json.dump(items, open(f"{OUT}/multi/items.json", "w"), indent=1)
print("multi", len(items))

# ---- single-image
os.makedirs(f"{OUT}/single/img", exist_ok=True)
pope = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/bench/data/POPE/data/*.parquet"))])
items, seen = [], set()
for split in ("random", "popular", "adversarial"):
    d = pope[pope.category == split]
    for ans in ("yes", "no"):
        # a POPE "yes" question is the same in all three splits; keep each (image, question) once
        d_ = d[(d.answer == ans) & ~d.apply(lambda r: (r.image_source, r.question) in seen, axis=1)]
        for r in d_.sample(10, random_state=0).itertuples():
            seen.add((r.image_source, r.question))
            fn = save(Image.open(io.BytesIO(r.image["bytes"])), f"{OUT}/single/img/{split}_{r.question_id}.jpg")
            items.append(dict(id=f"pope_{split}_{r.question_id}", source="POPE", split=split, images=[f"img/{fn}"],
                              question=r.question + "\nAnswer the question using a single word or phrase.",
                              choices=["Yes", "No"], answer=ans.capitalize()))
random.Random(0).shuffle(items)
json.dump(items, open(f"{OUT}/single/items.json", "w"), indent=1)
print("single", len(items))

# ---- COCO objects with masks
os.makedirs(f"{OUT}/coco", exist_ok=True)
z = np.load(f"{R}/outputs/efficiency/coco_items.npz", allow_pickle=True)
items = []
for p, m, name in zip(z["paths"], z["masks"], z["names"]):
    m = np.asarray(m, np.float32); m = m / 255.0 if m.max() > 1 else m
    if not 0.03 <= (m >= 0.5).mean() <= 0.60: continue
    b = os.path.basename(str(p))[:-4]
    save(Image.open(str(p)), f"{OUT}/coco/{b}.jpg")
    Image.fromarray(((m >= 0.5) * 255).astype(np.uint8)).save(f"{OUT}/coco/{b}_mask.png")
    items.append(dict(id=b, image=f"{b}.jpg", mask=f"{b}_mask.png", object=str(name)))
    if len(items) == 24: break
json.dump(items, open(f"{OUT}/coco/items.json", "w"), indent=1)
print("coco", len(items))

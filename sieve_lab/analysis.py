"""The measurements behind the tutorial's claims, each as one function.

    object_attention   how much of the last prompt token's attention lands on the queried object, per layer
    global_shares      how a single global top-k would split its tokens across images, per layer
    evaluate           accuracy, realised budget and time of one method on a list of questions
"""
import time

import numpy as np
import torch
from PIL import Image

from . import loop


def cell_mask(mask, grid, min_overlap=0.25):
    """Which tokens of an (h, w) grid lie on the object: a cell counts if the object covers at
    least `min_overlap` of its area (the paper's definition)."""
    gh, gw = grid
    m = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((gw * 8, gh * 8), Image.BILINEAR)) / 255.0
    return m.reshape(gh, 8, gw, 8).mean((1, 3)) >= min_overlap


@torch.no_grad()
def object_attention(m, image, mask, obj):
    """Ask "What is the <obj> doing in the image?" and read, at every softmax layer, the share of the
    last prompt token's attention that falls on the object's tokens. Chance is the object's share of
    the tokens; lift = share / chance (1 = no better than uniform)."""
    r = loop.run(m, [image], f"What is the {obj} doing in the image?", record=m.full)
    t = r["toks"][0]
    on = torch.tensor(cell_mask(mask, t["grid"]).reshape(-1))
    chance = float(on.float().mean())
    out = {"grid": t["grid"], "chance": chance, "share": {}, "lift": {}, "maps": {}}
    for l, a in r["attention"].items():
        s = a["score"].float()
        out["share"][l] = float(s[on].sum())
        out["lift"][l] = out["share"][l] / max(chance, 1e-9)
        out["maps"][l] = s.reshape(t["grid"]).numpy()
    return out


@torch.no_grad()
def global_shares(m, images, question, frac, choices=None):
    """At each softmax layer, rank every visual token of every image together and keep the top
    frac * n: the share of the survivors each image would get, next to the equal share n / N."""
    r = loop.run(m, images, question, record=m.full, choices=choices)
    n, N = r["n"], len(images)
    k = max(1, int(round(frac * n)))
    out = {}
    for l, a in r["attention"].items():
        top = torch.topk(a["score"], k).indices
        out[l] = [int((a["owner"][top] == i).sum()) for i in range(N)]
    return out, k


def evaluate(m, items, spec, name="", limit=None, verbose=False):
    """Run one method on a list of questions. Returns per-question rows and a summary dict."""
    rows = []
    t0 = time.perf_counter()
    for it in items[:limit]:
        r = loop.run(m, it["load"](), it["question"], spec, choices=it["choices"])
        if not r["feasible"]:
            return rows, {"method": name, "feasible": False}
        rows.append(dict(id=it["id"], n_images=len(it["images"]), answer=it["answer"], pred=r["answer"],
                         correct=r["answer"] == it["answer"], n=r["n"], avg_tokens=r["avg_tokens"],
                         budget=r["budget"], t_prefill=r["t_prefill"], seq_len=r["seq_len"]))
        if verbose:
            print(f"  {it['id']:<28} gold {it['answer']:<3} pred {r['answer']:<3} budget {r['budget']:.3f}")
    acc = 100 * np.mean([x["correct"] for x in rows])
    return rows, {"method": name, "feasible": True, "n_questions": len(rows), "accuracy": acc,
                  "budget": float(np.mean([x["budget"] for x in rows])),
                  "avg_tokens": float(np.mean([x["avg_tokens"] for x in rows])),
                  "prefill_s": float(np.mean([x["t_prefill"] for x in rows])),
                  "wall_s": time.perf_counter() - t0}


def image_mass(res):
    """Share of the last prompt token's visual attention that goes to each image, at each recorded layer."""
    out = {}
    for l, a in res["attention"].items():
        N = int(a["owner"].max()) + 1
        out[l] = [float(a["score"][a["owner"] == i].sum()) for i in range(N)]
    return out


def border_share(res, i=0):
    """At each recorded layer: the share of image i's attention on its outermost ring of tokens, and that
    ring's share of the tokens (what uniform attention would give). Attention sinks show up here."""
    t = res["toks"][i]
    gh, gw = t["grid"]
    out = {}
    for l, a in res["attention"].items():
        sel = a["owner"] == i
        s = a["score"][sel].float(); c = a["coords"][sel]
        ring = (c[:, 0] == 0) | (c[:, 1] == 0) | (c[:, 0] == gh - 1) | (c[:, 1] == gw - 1)
        out[l] = (float(s[ring].sum() / s.sum()), float(ring.float().mean()))
    return out


def score_by_hand(m, images, question, layer):
    """The attention score a method ranks with, computed step by step at one softmax layer, so it can be
    checked against loop.scores: run the layers below, project the last token's query and every key, softmax,
    keep the visual columns, average over heads, renormalise."""
    import torch
    p = loop.prepare(m, images, question, lambda n, N: {})
    h, owner = p["emb"], p["owner"]
    pos, cache = torch.arange(h.shape[1]), m.new_cache()
    with torch.no_grad():
        for li in range(layer):
            h = m.run_layer(li, h, pos, cache)
        rows = m.attn_rows(layer, h, torch.tensor([h.shape[1] - 1]), pos)[:, 0]   # [heads, T]
        vis = (owner >= 0).nonzero().squeeze(1)
        per_head = rows[:, vis] / rows[:, vis].sum(-1, keepdim=True)
        score = per_head.mean(0)
        ref = loop.scores(m, layer, h, owner, pos, "last")
    return {"rows": rows.cpu(), "per_head": per_head.cpu(), "score": score.cpu(), "ref": ref.cpu(),
            "visual_share_of_row": rows[:, vis].sum(-1).cpu(), "n_heads": rows.shape[0]}

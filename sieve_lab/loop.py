"""Prefill one layer at a time, reducing visual tokens between layers as a method's schedule says.

`run(model, images, question, spec)` is the single entry point. It returns the model's answer and a
record of what happened: how many visual tokens each layer saw, what every stage scored, kept and
merged, the attention rows that were read, and wall-clock times.
"""
import time

import torch

from .methods import allocate, merge_similar, recycle_clusters, reduce_image


def scores(m, li, h_in, owner, pos, scorer):
    """Attention each alive visual token receives at softmax layer li, normalised to sum to 1.
    last:   from the final prompt token (FastV, PyramidDrop, SIEVE)
    raters: from the question tokens that attend to vision more than average (SparseVLM)"""
    img = torch.nonzero(owner >= 0).squeeze(1)
    T = h_in.shape[1]
    if scorer == "last":
        a = m.attn_rows(li, h_in, torch.tensor([T - 1]), pos)[:, 0][:, img]          # [heads, n]
        return (a / (a.sum(-1, keepdim=True) + 1e-12)).mean(0).cpu()
    q_idx = torch.arange(int(img.max()) + 1, T)
    a = m.attn_rows(li, h_in, q_idx, pos)[:, :, img].mean(0)                          # [nq, n]
    rel = a.sum(1)
    s = a[rel >= rel.mean()].mean(0)
    return (s / (s.sum() + 1e-12)).cpu()


def prepare(m, images, question, spec, prefix=""):
    """Encode the images, apply the method's pre-decoder step, and build the prompt embeddings."""
    t0 = time.perf_counter()
    toks = m.image_tokens(images)
    t_vis = time.perf_counter() - t0
    n = sum(t["feats"].shape[0] for t in toks)
    method = spec(n, len(images)) if callable(spec) else spec
    if method is None:
        return None
    feats, coords = [], []
    for t in toks:
        if method.get("pre"):
            k = max(1, int(round(method["frac"] * t["feats"].shape[0])))
            f, c = reduce_image(t, method["pre"], k)
        else:
            f, c = t["feats"], t["coords"]
        feats.append(f); coords.append(c)
    ids = m.prompt_ids(len(images), question, prefix)
    emb, owner, crd = m.build(ids, feats, coords)
    return dict(emb=emb, owner=owner, coords=crd, method=method, toks=toks, n=n, t_vision=t_vis)


@torch.no_grad()
def prefill(m, emb, owner, coords, schedule=(), record=(), seed=0):
    """Run every decoder layer over the prompt, applying `schedule`.

    record: softmax layers at which to store the last prompt token's attention over the visual tokens
    alive there, without removing anything (used by the attention-across-depth analysis)."""
    t0 = time.perf_counter()
    stages = {s["layer"]: s for s in schedule}
    cache = m.new_cache()
    h, pos = emb, torch.arange(emb.shape[1])
    per_layer, seq_len, log, att = [], [], [], {}
    gen = torch.Generator().manual_seed(seed)
    ids = sorted(set(owner[owner >= 0].tolist()))
    for li in range(m.L):
        h_in = h
        per_layer.append(int((owner >= 0).sum())); seq_len.append(h.shape[1])
        h = m.run_layer(li, h, pos, cache)
        if li in record:
            img = torch.nonzero(owner >= 0).squeeze(1)
            att[li] = dict(score=scores(m, li, h_in, owner, pos, "last"), owner=owner[img].clone(),
                           coords=coords[img].clone())
        st = stages.get(li)
        if st is None:
            continue
        img = torch.nonzero(owner >= 0).squeeze(1)
        if st.get("drop_all"):                       # ToDRE: no visual token continues past this layer
            log.append(dict(layer=li, alive_per_img=[int((owner == k).sum()) for k in ids], kept_per_img=[0] * len(ids)))
            sel = torch.nonzero(owner < 0).squeeze(1)
            h, owner, coords, pos = h[:, sel], owner[sel], coords[sel], pos[sel]
            continue
        n_alive, keep_total = img.numel(), min(st["keep"], img.numel())
        if keep_total >= n_alive:
            continue
        score = (torch.rand(n_alive, generator=gen) if st.get("random")
                 else scores(m, li, h_in, owner, pos, st.get("scorer", "last")).float())
        n_rec = max(1, round(0.1 * keep_total)) if st.get("merge") == "recycle" else 0
        keep_total -= n_rec
        io = owner[img]
        per_img = [torch.nonzero(io == k).squeeze(1) for k in ids]
        quota = allocate([score[j] for j in per_img], keep_total, st.get("alloc", "global"), st.get("qmin", 4))
        keep = (torch.topk(score, keep_total).indices if quota is None else
                torch.cat([j[torch.topk(score[j], min(q, j.numel())).indices] for j, q in zip(per_img, quota)]))
        keep = keep.sort().values
        drop_mask = torch.ones(n_alive, dtype=torch.bool); drop_mask[keep] = False
        drop = torch.nonzero(drop_mask).squeeze(1)
        kg, dg = img[keep], img[drop]
        entry = dict(layer=li, alive_per_img=[j.numel() for j in per_img],
                     kept_per_img=[int((io[keep] == k).sum()) for k in ids], score=score.clone(),
                     owner=io.clone(), coords=coords[img].clone(), keep=keep.clone(), drop=drop.clone())
        extra = torch.zeros(0, dtype=torch.long)
        if st.get("merge") == "similar" and dg.numel():
            same = (owner[dg][:, None] == owner[kg][None, :]).to(h.device)
            dv = lambda x: (x + 1e-6).to(h.device)
            h[0, kg], tgt = merge_similar(h[0, kg], h[0, dg], dv(score[keep]), dv(score[drop]), same)
            entry["merge_tgt"] = tgt.cpu()
        elif n_rec and dg.numel():
            merged, centres = recycle_clusters(h[0, dg], score[drop], n_rec)
            extra = dg[centres]; h[0, extra] = merged
        log.append(entry)
        sel = torch.cat([torch.nonzero(owner < 0).squeeze(1), kg, extra]).unique().sort().values
        h, owner, coords, pos = h[:, sel], owner[sel], coords[sel], pos[sel]
    return dict(h=h, cache=cache, pos=pos, owner=owner, coords=coords, per_layer=per_layer, seq_len=seq_len, stages=log,
                attention=att, t_prefill=time.perf_counter() - t0)


@torch.no_grad()
def run(m, images, question, spec=None, choices=None, prefix=None, max_new=0, record=()):
    """Answer one question under one method.

    choices: candidate first tokens (e.g. ["A", "B", "C"] or ["Yes", "No"]). The answer is the choice
             with the highest next-token logit, which needs no decoding and cannot drift into prose.
    prefix:  text appended after the assistant turn starts. With option letters it defaults to
             "The answer is (", the prompt the paper fixed for Qwen3.5 (it otherwise narrates).
    max_new: also decode up to this many tokens greedily, to see the free-form answer.
    """
    spec = spec or (lambda n, N: {})
    if prefix is None:
        prefix = "The answer is (" if choices and all(len(c) == 1 and c.isupper() for c in choices) else ""
    p = prepare(m, images, question, spec, prefix)
    if p is None:
        return dict(answer=None, feasible=False)
    out = prefill(m, p["emb"], p["owner"], p["coords"], p["method"].get("schedule", ()), record)
    logits = m.head(m.norm(out["h"][:, -1:]))[0, -1].float().cpu()
    res = dict(feasible=True, n=p["n"], n_images=len(images), method=p["method"], per_layer=out["per_layer"],
               avg_tokens=sum(out["per_layer"]) / m.L, final_tokens=out["per_layer"][-1], seq_len=out["seq_len"],
               stages=out["stages"], attention=out["attention"], toks=p["toks"],
               # the visual tokens entering the decoder and those alive after the last layer: (owner, grid coords)
               entering=(p["owner"][p["owner"] >= 0], p["coords"][p["owner"] >= 0]),
               surviving=(out["owner"][out["owner"] >= 0], out["coords"][out["owner"] >= 0]),
               t_vision=p["t_vision"], t_prefill=out["t_prefill"])
    res["budget"] = res["avg_tokens"] / res["n"]
    if choices:
        cid = [m.tok.encode(c, add_special_tokens=False)[0] for c in choices]
        cid += [m.tok.encode(" " + c, add_special_tokens=False)[0] for c in choices]
        lp = torch.log_softmax(logits, -1)
        sc = torch.stack([torch.logsumexp(lp[[cid[i], cid[i + len(choices)]]], 0) for i in range(len(choices))])
        res["answer"], res["choice_logprob"] = choices[int(sc.argmax())], sc.tolist()
    if max_new:
        tok, gen, p_ = logits.argmax()[None, None].to(m.device), [], int(out["pos"][-1]) + 1
        for _ in range(max_new):
            if int(tok) == m.eos_id:
                break
            gen.append(int(tok))
            x = m.embed(tok)
            pp = torch.tensor([p_])
            for li in range(m.L):
                x = m.run_layer(li, x, pp, out["cache"])
            tok = m.head(m.norm(x))[:, -1:].argmax(-1); p_ += 1
        res["text"] = prefix + m.tok.decode(gen, skip_special_tokens=True)
        res.setdefault("answer", res["text"])
    return res

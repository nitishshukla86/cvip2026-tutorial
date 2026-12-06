"""Token-reduction methods, all expressed in one format so they can be compared at the same budget.

A *method* is a function spec(n, N) of the number of visual tokens n and the number of images N. It
returns a dict with up to three keys:

    pre       how each image is reduced before the decoder: "pool", "visionzip", "divprune", "random"
    frac      the fraction of each image's tokens that `pre` keeps
    schedule  a list of stages, each applied after one decoder layer:
              {layer, keep, scorer: last|raters|random, alloc: global|uniform, merge: None|similar|recycle}

or None when no schedule of that shape can meet the budget. The prefill loop (sieve_lab.loop) runs
any such dict. Single-image methods (VisionZip, DivPrune, FastV, PyramidDrop, SparseVLM) and SIEVE
are all written this way, at a matched *depth-averaged* budget (sieve_lab.budget).
"""
import math

import torch
import torch.nn.functional as F


# ============================================================================ before the decoder
def closest_grid(h, w, n):
    """The (gh, gw) <= (h, w) whose product is closest to n, keeping the aspect ratio within 1.5x."""
    best = None
    for gh in range(1, h + 1):
        gw = min(w, max(1, round(n / gh)))
        dev = abs(math.log((gh / gw) / (h / w)))
        if dev > math.log(1.5) and best is not None:
            continue
        key = (abs(gh * gw - n), dev)
        if best is None or key < best[0]:
            best = (key, (gh, gw))
    return best[1]


def pool_grid(feats, grid_hw, n_keep):
    """Average-pool an (h, w) token grid to about n_keep tokens. Every token contributes to one
    pooled token, so nothing is discarded. Returns (feats, coords) with coords on the original grid."""
    h, w = grid_hw
    g = closest_grid(h, w, n_keep)
    x = feats.T.reshape(1, -1, h, w).float()
    y = F.adaptive_avg_pool2d(x, g)[0]
    out = y.reshape(y.shape[0], -1).T.to(feats.dtype)
    rr, cc = torch.meshgrid(torch.arange(g[0]), torch.arange(g[1]), indexing="ij")
    coords = torch.stack([(rr.flatten().float() + 0.5) * h / g[0] - 0.5,
                          (cc.flatten().float() + 0.5) * w / g[1] - 0.5], 1)
    return out, coords


def divprune_idx(feats, n_keep):
    """DivPrune (CVPR 2025): greedily keep the token farthest (in cosine distance) from those kept so far."""
    n = feats.shape[0]
    if n_keep >= n:
        return torch.arange(n)
    x = F.normalize(feats.float(), dim=-1)
    dist = 1 - x @ x.T
    sel = [int(dist.mean(1).argmax())]
    min_d = dist[sel[0]].clone(); min_d[sel[0]] = -1
    for _ in range(n_keep - 1):
        i = int(min_d.argmax()); sel.append(i)
        min_d = torch.minimum(min_d, dist[i]); min_d[sel] = -1
    return torch.tensor(sorted(sel))


def todre_idx(feats, n_keep):
    """ToDRE (ECCV 2026), stage 1: greedy max-sum diversity. The pivot is the token closest to the mean
    direction (Qwen's vision tower has no [CLS]); each next token minimises its summed cosine similarity
    to the tokens kept so far."""
    n = feats.shape[0]
    if n_keep >= n:
        return torch.arange(n)
    x = F.normalize(feats.float(), dim=-1)
    mu = F.normalize(x.mean(0, keepdim=True), dim=-1)
    sel = [int((x @ mu.T).squeeze(1).argmax())]
    cum = x @ x[sel[0]]; cum[sel[0]] = float("inf")
    for _ in range(n_keep - 1):
        i = int(cum.argmin()); sel.append(i)
        cum = cum + x @ x[i]; cum[sel] = float("inf")
    return torch.tensor(sorted(sel))


def visionzip_reduce(feats, n_keep, dominant_frac=54 / 64):
    """VisionZip (CVPR 2025): keep 'dominant' tokens and merge the rest into a few 'contextual' ones.
    Its CLIP version ranks by [CLS] attention. Qwen's vision tower has no [CLS] token, so, as in the
    paper's Qwen runs, tokens are ranked by feature norm. Returns (feats, source index per token)."""
    n = feats.shape[0]
    if n_keep >= n:
        return feats, torch.arange(n)
    n_dom = max(1, int(round(n_keep * dominant_frac)))
    n_ctx = n_keep - n_dom
    dom = torch.topk(feats.float().norm(dim=-1), n_dom).indices.sort().values
    rest_mask = torch.ones(n, dtype=torch.bool); rest_mask[dom] = False
    rest = torch.nonzero(rest_mask).squeeze(1)
    out, src = [feats[dom]], [dom]
    if n_ctx > 0 and rest.numel():
        tgt = rest[::max(1, rest.numel() // n_ctx)][:n_ctx]
        assign = (F.normalize(feats[rest].float(), dim=-1) @ F.normalize(feats[tgt].float(), dim=-1).T).argmax(1)
        ctx = torch.zeros(tgt.numel(), feats.shape[1]).index_add_(0, assign, feats[rest].float())
        out.append((ctx / torch.bincount(assign, minlength=tgt.numel()).clamp(min=1)[:, None]).to(feats.dtype))
        src.append(tgt)
    return torch.cat(out), torch.cat(src)


def reduce_image(t, kind, n_keep, seed=0):
    """Apply a pre-decoder reduction to one image's tokens (a dict from QwenVL.image_tokens)."""
    f, c = t["feats"], t["coords"]
    if kind == "pool":
        return pool_grid(f, t["grid"], n_keep)
    if kind == "visionzip":
        out, src = visionzip_reduce(f.cpu(), n_keep)
        return out.to(f.device), c[src]
    if kind == "divprune":
        s = divprune_idx(f.cpu(), n_keep)
        return f[s], c[s]
    if kind == "todre":
        s = todre_idx(f.cpu(), n_keep)
        return f[s], c[s]
    if kind == "random":
        s = torch.randperm(f.shape[0], generator=torch.Generator().manual_seed(seed))[:n_keep].sort().values
        return f[s], c[s]
    raise ValueError(kind)


# ============================================================================ inside the decoder
def allocate(scores_by_img, total, mode, floor=4):
    """How many of `total` kept tokens each image gets. "global": no quota (one top-k over all
    images, returns None). "uniform": an equal share per image, at least `floor` each."""
    sizes = [s.numel() for s in scores_by_img]
    if mode == "global" or len(sizes) == 1:
        return None
    w = torch.ones(len(sizes))
    q = (w / w.sum() * total).floor().long()
    q = torch.minimum(torch.clamp(q, min=floor), torch.tensor(sizes))
    diff, order, i = total - int(q.sum()), list(range(len(sizes))), 0
    while diff != 0 and i < 10 * len(order):
        k = order[i % len(order)]
        if diff > 0 and q[k] < sizes[k]:
            q[k] += 1; diff -= 1
        elif diff < 0 and q[k] > min(floor, sizes[k]):
            q[k] -= 1; diff += 1
        i += 1
    return q.tolist()


def merge_similar(h_keep, h_drop, w_keep, w_drop, same):
    """Fold each removed token into its most cosine-similar survivor *from the same image*, as a
    score-weighted average. Returns (merged survivors, target index of each removed token)."""
    sim = F.normalize(h_drop.float(), dim=-1) @ F.normalize(h_keep.float(), dim=-1).T
    tgt = sim.masked_fill(~same, float("-inf")).argmax(1)
    acc = h_keep.float() * w_keep[:, None]
    wk = w_keep.clone()
    acc.index_add_(0, tgt, h_drop.float() * w_drop[:, None])
    wk.index_add_(0, tgt, w_drop)
    return (acc / wk[:, None].clamp(min=1e-12)).to(h_keep.dtype), tgt


def recycle_clusters(h_drop, score_drop, n_out, frac=0.3):
    """SparseVLM's token recycling: the top `frac` of removed tokens by score, clustered around the
    n_out highest-scoring ones and averaged. Returns (merged [n_out, D], local index of each centre)."""
    if n_out <= 0 or h_drop.shape[0] == 0:
        return h_drop[:0], torch.zeros(0, dtype=torch.long)
    m = max(n_out, int(math.ceil(frac * h_drop.shape[0])))
    cand = torch.topk(score_drop, min(m, score_drop.numel())).indices
    centres = cand[:n_out]
    assign = (F.normalize(h_drop[cand].float(), dim=-1) @ F.normalize(h_drop[centres].float(), dim=-1).T).argmax(1)
    acc = torch.zeros(centres.numel(), h_drop.shape[1], device=h_drop.device).index_add_(0, assign, h_drop[cand].float())
    return (acc / torch.bincount(assign, minlength=centres.numel()).clamp(min=1)[:, None]).to(h_drop.dtype), centres


# ============================================================================ budget solvers
def solve_schedule(n_img, L, stages, target_avg, ratio=0.5):
    """Keep counts k_j = k_1 * ratio^(j-1) for stages after the given layers, so that the visual tokens
    averaged over all L layers equal target_avg. None if the unavoidable prefix (n_img tokens through
    layers 0..stages[0]) already exceeds the budget."""
    spans = [(stages[i + 1] if i + 1 < len(stages) else L - 1) - l for i, l in enumerate(stages)]
    budget = target_avg * L - n_img * (stages[0] + 1)
    denom = sum(s * ratio ** i for i, s in enumerate(spans))
    if budget <= 0 or denom <= 0:
        return None
    k1 = budget / denom
    return [max(1, int(round(min(n_img, k1 * ratio ** i)))) for i in range(len(stages))]


def solve_ratio(n_img, L, stages, target_avg):
    """PyramidDrop: one ratio r with k_j = n_img * r^j, found by bisection to meet the budget."""
    lo, hi = 1e-4, 1.0
    for _ in range(60):
        r = (lo + hi) / 2
        tot = n_img * (stages[0] + 1)
        for i, l in enumerate(stages):
            tot += n_img * r ** (i + 1) * ((stages[i + 1] if i + 1 < len(stages) else L - 1) - l)
        lo, hi = (lo, r) if tot / L > target_avg else (r, hi)
    return [max(1, int(round(n_img * lo ** (i + 1)))) for i in range(len(stages))]


def snap_layers(layers, full):
    """Move each stage to the nearest softmax-attention layer (ties go deeper), keeping them increasing."""
    full, out = sorted(full), []
    for l in layers:
        s = min(full, key=lambda f: (abs(f - l), -f))
        if out and s <= out[-1]:
            later = [f for f in full if f > out[-1]]
            if not later:
                raise ValueError(f"no attention layer left for stage {l} after {out}")
            s = later[0]
        out.append(s)
    return out


def place_stages(first, L, S, mode="late"):
    """Layers for S stages. late (SIEVE): the first at `first`, the rest in the second half.
    early: all in the first half. even: spread evenly over the remaining depth."""
    span = L - first
    if mode == "even":
        return [first + (j * span) // S for j in range(S)]
    if mode == "early":
        return [first + (j * span) // (2 * S) for j in range(S)]
    if mode == "late":
        return [first] + [first + span // 2 + (j * span) // (2 * S) for j in range(1, S)]
    raise ValueError(mode)


# ============================================================================ methods
def full():
    """No reduction."""
    return lambda n, N: {}


def pre_only(kind, frac):
    """A pre-decoder method at budget `frac`: every layer sees frac * n tokens, so the depth average is frac * n."""
    return lambda n, N: {"pre": kind, "frac": frac}


def fastv(frac, L, full_layers):
    """FastV (ECCV 2024): one cut after layer 2 (snapped to the first softmax layer), ranked by the
    last prompt token's attention, one global top-k over all images."""
    def f(n, N):
        l = snap_layers([2], full_layers)[0]
        keep = int((L * frac * n - (l + 1) * n) / (L - l - 1))
        if keep < 1:
            return None
        return {"schedule": [{"layer": l, "keep": keep, "scorer": "last", "alloc": "global"}]}
    return f


def pdrop(frac, L, full_layers):
    """PyramidDrop (CVPR 2025): four cuts at L/4 intervals with one geometric ratio, global top-k."""
    def f(n, N):
        st = snap_layers([2] + [L * j // 4 for j in (1, 2, 3)], full_layers)
        return {"schedule": [{"layer": l, "keep": c, "scorer": "last", "alloc": "global"}
                             for l, c in zip(st, solve_ratio(n, L, st, frac * n))]}
    return f


def sparsevlm(frac, L, full_layers):
    """SparseVLM (ICML 2025): three cuts ranked by the question tokens that attend to vision ('raters'),
    with removed tokens partly recycled into a few cluster tokens. Global top-k."""
    def f(n, N):
        st = snap_layers([2, round(6 * L / 32), round(15 * L / 32)], full_layers)
        c = solve_schedule(n, L, st, frac * n)
        return {"schedule": [{"layer": l, "keep": x, "scorer": "raters", "alloc": "global", "merge": "recycle"}
                             for l, x in zip(st, c)]} if c else None
    return f


def sieve(frac, L, full_layers, first=2, smin=2, smax=4, gamma=0.5, alpha=2.0, beta=0.75, qmin=4,
          pre="pool", alloc="uniform", merge="similar", placement="late", scorer="last", stages=None):
    """SIEVE. Each knob is one of the paper's design choices, so every ablation is one argument away.

      pre="pool"        pool each image to m = min(alpha * frac, beta) * n tokens before the decoder (None: off)
      S(N)              number of stages, clip(N, smin, smax)
      placement="late"  first stage after `first`, the rest in the second half of the decoder
      gamma             keep counts fall as k_j = k_1 * gamma^(j-1); k_1 is solved so the depth average is frac * n
      alloc="uniform"   equal quota per image at every stage (at least qmin); "global" = one top-k over all images
      merge="similar"   fold each removed token into its most similar survivor of the same image (None: drop it)
      scorer="last"     rank by the last prompt token's attention ("random" is the control)
    """
    def f(n, N):
        S = max(smin, min(N, smax))
        st = stages or snap_layers(place_stages(first, L, S, placement), full_layers)
        m = int(min(alpha * frac, beta) * n) if pre else n
        c = solve_schedule(m, L, st, frac * n, ratio=gamma)
        if not c:
            return None
        sch = []
        for l, x in zip(st, c):
            s = {"layer": l, "keep": x, "alloc": alloc, "qmin": qmin}
            s.update({"random": True} if scorer == "random" else {"scorer": scorer})
            if merge:
                s["merge"] = merge
            sch.append(s)
        spec = {"schedule": sch}
        if pre:
            spec.update({"pre": pre, "frac": m / n})
        return spec
    return f


def todre(frac, L, drop_layer=20):
    """ToDRE (ECCV 2026): max-sum diverse subset before the decoder, then every visual token dropped
    after `drop_layer` (their layer 27 of 32, scaled to 20 of 24). With nothing kept after the drop,
    the budget fixes the pre-decoder count: k = frac * n * L / (drop_layer + 1)."""
    def f(n, N):
        k = max(1, min(n, round(frac * n * L / (drop_layer + 1))))
        return {"pre": "todre", "frac": k / n, "schedule": [{"layer": drop_layer, "drop_all": True}]}
    return f


def per_image(spec):
    """A single-image method applied to each image independently: every cut keeps an equal share per image
    (at least 4 each) instead of one global top-k. Pre-decoder methods already reduce each image on its own."""
    def f(n, N):
        s = spec(n, N)
        if s is None:
            return None
        s = dict(s)
        if "schedule" in s:
            s["schedule"] = [dict(st, alloc="uniform", qmin=4) for st in s["schedule"]]
        return s
    return f


def baselines(frac, L, full_layers):
    """The single-image methods the paper compares against, at budget `frac`."""
    return {"random": pre_only("random", frac), "pool": pre_only("pool", frac),
            "visionzip": pre_only("visionzip", frac), "divprune": pre_only("divprune", frac),
            "todre": todre(frac, L), "fastv": fastv(frac, L, full_layers), "pdrop": pdrop(frac, L, full_layers),
            "sparsevlm": sparsevlm(frac, L, full_layers)}


def all_methods(frac, L, full_layers):
    """Full model, every single-image baseline, and SIEVE, at the same budget."""
    return {"full": full(), **baselines(frac, L, full_layers), "sieve": sieve(frac, L, full_layers)}

"""Plots used in the notebook. Colours follow the lecture slides: image 1 amber, image 2 green,
image 3 violet, image 4 rose; SIEVE blue; the uncompressed model a dashed black line; baselines grey."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

IMG = ["#D9822B", "#3C9A5F", "#7B5EA7", "#C2456A"]
SIEVE, FULL, BASE, DARK = "#2F6DB5", "#222222", "#9AA0A6", "#4A4F55"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titlesize": 10})


def show_images(images, titles=None, size=2.8):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size), squeeze=False)
    for i, (a, im) in enumerate(zip(ax[0], images)):
        a.imshow(im); a.axis("off")
        a.set_title(titles[i] if titles else f"image {i + 1}", color=IMG[i % 4])
    plt.tight_layout(); plt.show()


def _resized(im, t):
    return np.asarray(im.convert("RGB").resize(t["size"]))


def _cells(coords, grid):
    """Pixel rectangles (x, y, w, h) of tokens at `coords` on a 32-px grid, sized by how many
    distinct rows and columns the token set has (a pooled token covers several original cells)."""
    gh, gw = grid
    rows, cols = np.unique(coords[:, 0]), np.unique(coords[:, 1])
    ch, cw = 32 * gh / len(rows), 32 * gw / len(cols)
    return [(c * 32 + 16 - cw / 2, r * 32 + 16 - ch / 2, cw, ch) for r, c in coords], (ch, cw)


def token_map(ax, im, t, all_coords, kept_coords, title=None, color="#2F6DB5"):
    """Draw an image with the tokens not in `kept_coords` darkened."""
    ax.imshow(_resized(im, t)); ax.set_xticks([]); ax.set_yticks([])
    rects, (ch, cw) = _cells(all_coords, t["grid"])
    kept = {tuple(np.round(c, 3)) for c in kept_coords}
    for (x, y, w, h), c in zip(rects, all_coords):
        if tuple(np.round(c, 3)) not in kept:
            ax.add_patch(Rectangle((x, y), w, h, color="black", alpha=0.72, lw=0))
        else:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=0.6, alpha=0.9))
    if title:
        ax.set_title(title)


def stage_maps(res, images):
    """One row per image: the input, the tokens entering the decoder, then the survivors of each stage."""
    st, N = res["stages"], len(images)
    cols = 2 + len(st)
    fig, axes = plt.subplots(N, cols, figsize=(2.3 * cols, 2.3 * N), squeeze=False)
    for i in range(N):
        t = res["toks"][i]
        axes[i, 0].imshow(_resized(images[i], t)); axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
        axes[i, 0].set_ylabel(f"image {i + 1}", color=IMG[i % 4], fontsize=10)
        if st:
            base = st[0]["coords"][st[0]["owner"] == i].numpy()
        else:
            base = t["coords"].numpy()
        n_in = len(base)
        token_map(axes[i, 1], images[i], t, base, base, None)
        for j, s in enumerate(st):
            own, crd, kp = s["owner"].numpy(), s["coords"].numpy(), s["keep"].numpy()
            token_map(axes[i, 2 + j], images[i], t, base, crd[kp][own[kp] == i])
            if i == 0:
                axes[i, 2 + j].set_title(f"after layer {s['layer']}\nkeep {sum(s['kept_per_img'])}")
            axes[i, 2 + j].set_xlabel(f"{s['kept_per_img'][i]} tokens", fontsize=8)
        axes[i, 0].set_xlabel(f"{t['feats'].shape[0]} tokens", fontsize=8)
        axes[i, 1].set_xlabel(f"{n_in} tokens", fontsize=8)
    axes[0, 0].set_title("input"); axes[0, 1].set_title("entering the decoder")
    plt.tight_layout(); plt.show()


def final_owner(res):
    """For every token entering the first stage, the index (into the last stage's survivors) of the
    final token it was merged into, following the merges through every stage."""
    st = res["stages"]
    pos = np.arange(len(st[0]["owner"]))
    for s in st:
        kp, dr = s["keep"].numpy(), s["drop"].numpy()
        mp = np.zeros(len(s["owner"]), int)
        mp[kp] = np.arange(len(kp))
        mp[dr] = s["merge_tgt"].numpy() if s.get("merge_tgt") is not None else -1
        pos = np.where(pos >= 0, mp[np.clip(pos, 0, None)], -1)
    return pos


def merge_map(res, images):
    """Colour each token entering the decoder by the final token that absorbed it (outlined in white:
    the token that survived every stage). Black: removed without merging."""
    st = res["stages"]
    if not st or st[0].get("merge_tgt") is None:
        print("this method does not merge"); return
    s0, last = st[0], st[-1]
    own, crd = s0["owner"].numpy(), s0["coords"].numpy()
    lab = final_owner(res)
    kp_last = last["keep"].numpy()
    surv = {(int(o), *np.round(c, 3)) for o, c in zip(last["owner"].numpy()[kp_last], last["coords"].numpy()[kp_last])}
    cmap = plt.get_cmap("tab10")
    pal = np.array([cmap(j % 10)[:3] for j in range(len(kp_last))])
    N = len(images)
    fig, axes = plt.subplots(1, N, figsize=(3.1 * N, 3.1), squeeze=False)
    for i in range(N):
        t, sel = res["toks"][i], own == i
        ax = axes[0, i]; ax.imshow(_resized(images[i], t)); ax.set_xticks([]); ax.set_yticks([])
        rects, _ = _cells(crd[sel], t["grid"])
        for (x, y, w, h), l, c in zip(rects, lab[sel], crd[sel]):
            ax.add_patch(Rectangle((x, y), w, h, color=pal[l] if l >= 0 else "black", alpha=0.6, lw=0))
            if (i, *np.round(c, 3)) in surv:
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="white", lw=1.8))
        ax.set_title(f"image {i + 1}: {int(sel.sum())} tokens -> {last['kept_per_img'][i]}", color=IMG[i % 4])
    plt.suptitle("each colour is one final token and the cells averaged into it (always from the same image)", y=1.02)
    plt.tight_layout(); plt.show()


def attention_maps(im, t, maps, mask_cells=None, layers=None):
    layers = layers or sorted(maps)
    fig, axes = plt.subplots(1, len(layers) + 1, figsize=(2.2 * (len(layers) + 1), 2.4))
    axes[0].imshow(_resized(im, t)); axes[0].axis("off"); axes[0].set_title("image")
    if mask_cells is not None:
        axes[0].contour(np.kron(mask_cells, np.ones((32, 32))), levels=[0.5], colors="white", linewidths=1.2)
    for a, l in zip(axes[1:], layers):
        a.imshow(maps[l], cmap="magma"); a.axis("off"); a.set_title(f"layer {l}")
        if mask_cells is not None:
            a.contour(mask_cells.astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
    plt.tight_layout(); plt.show()


def plot_profiles(profiles, L, full_layers=None, n=None, budget=None, ax=None):
    """Visual tokens per layer for several methods; the area under each line is its cost."""
    ax = ax or plt.subplots(figsize=(7, 3.2))[1]
    for name, prof in profiles.items():
        if prof is None:
            continue
        c = SIEVE if "sieve" in name.lower() else FULL if name == "full" else None
        ax.step(range(L), prof, where="post", label=f"{name} (avg {np.mean(prof):.0f})", color=c,
                ls="--" if name == "full" else "-", lw=2 if c else 1.3)
    if budget is not None and n:
        ax.axhline(budget * n, color="crimson", lw=1, ls=":", label=f"budget B n = {budget * n:.0f}")
    for l in full_layers or ():
        ax.axvline(l, color="#ddd", lw=0.8, zorder=0)
    ax.set_xlabel("decoder layer (grey lines: softmax-attention layers)"); ax.set_ylabel("visual tokens alive")
    ax.legend(fontsize=7, frameon=False, ncol=2); return ax


def bar_results(df, title, ref=None):
    """Accuracy bars for a results table with columns method, accuracy."""
    fig, ax = plt.subplots(figsize=(7, 2.8))
    cols = [SIEVE if m.startswith("sieve") else FULL if m == "full" else BASE for m in df["method"]]
    ax.bar(df["method"], df["accuracy"], color=cols)
    for x, v in enumerate(df["accuracy"]):
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("accuracy (%)"); ax.set_title(title); plt.xticks(rotation=25, ha="right")
    plt.tight_layout(); plt.show()


# ------------------------------------------------------------------ evidence circles and survivors
from matplotlib.patches import Ellipse   # noqa: E402


def circle(ax, boxes, sx=1.0, sy=1.0, color="#FFD400", pad=8, off=0.0, lw=2.2):
    """Draw an ellipse around each evidence box (x1, y1, x2, y2), scaled by (sx, sy)."""
    for x1, y1, x2, y2 in boxes or ():
        ax.add_patch(Ellipse(((x1 + x2) / 2 * sx + off, (y1 + y2) / 2 * sy + off),
                             (x2 - x1) * sx * 1.2 + pad, (y2 - y1) * sy * 1.2 + pad, fill=False, ec=color, lw=lw))


def survivors(ax, im, t, res, i, boxes=None, title=None, which="surviving", stage=None):
    """Image i as the model saw it, darkened except for the cells of the surviving tokens.
    which="surviving": alive after the last layer; "entering": entering the decoder;
    stage=j: kept by stage j. Returns (tokens inside the evidence, tokens shown)."""
    W, H = t["size"]
    arr = np.asarray(im.convert("RGB").resize((W, H))).astype(float)
    out = arr * 0.25
    e_own, e_crd = res["entering"]
    ec = e_crd[e_own == i].numpy()
    gh, gw = t["grid"]
    ch, cw = 32 * gh / np.unique(ec[:, 0]).size, 32 * gw / np.unique(ec[:, 1]).size
    if stage is not None and "keep" not in res["stages"][stage]:      # a stage that drops every visual token
        own, crd = np.zeros(0), np.zeros((0, 2))
    elif stage is not None:
        s = res["stages"][stage]
        own, crd = s["owner"][s["keep"]].numpy(), s["coords"][s["keep"]].numpy()
    else:
        own, crd = (x.numpy() for x in res[which])
    kc = crd[own == i]
    sx, sy = (W / im.size[0], H / im.size[1])
    n_in = 0
    for r_, c_ in kc:
        y0, x0 = r_ * 32 + 16 - ch / 2, c_ * 32 + 16 - cw / 2
        Y0, X0, Y1, X1 = int(max(0, round(y0))), int(max(0, round(x0))), int(min(H, round(y0 + ch))), int(min(W, round(x0 + cw)))
        out[Y0:Y1, X0:X1] = arr[Y0:Y1, X0:X1]
        cx, cy = (c_ * 32 + 16) / sx, (r_ * 32 + 16) / sy
        n_in += any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in boxes or ())
    ax.imshow(out.astype(np.uint8)); ax.set_xticks([]); ax.set_yticks([])
    for r_, c_ in kc:
        ax.add_patch(Rectangle((c_ * 32 + 16 - cw / 2, r_ * 32 + 16 - ch / 2), cw, ch, fill=False, ec="#4FA3FF", lw=0.8))
    circle(ax, boxes, sx, sy)
    if title:
        ax.set_title(title, fontsize=8)
    if boxes:
        ax.set_xlabel(f"{n_in} of {len(kc)} tokens in the circle", fontsize=7)
    return n_in, len(kc)


def compare_methods(item, images, runs, i=0):
    """One row: the image with its evidence circled, then each method's surviving tokens."""
    boxes = (item.get("boxes") or [[]] * len(images))[i]
    fig, ax = plt.subplots(1, 1 + len(runs), figsize=(2.3 * (1 + len(runs)), 2.3), squeeze=False)
    ax = ax[0]
    ax[0].imshow(images[i]); ax[0].set_xticks([]); ax[0].set_yticks([]); circle(ax[0], boxes)
    ax[0].set_title(f"image {i + 1}" if len(images) > 1 else "input", fontsize=8)
    for a, (name, r) in zip(ax[1:], runs.items()):
        if not r["feasible"]:
            a.axis("off"); a.set_title(f"{name}\ninfeasible", fontsize=8); continue
        mark = "✓" if r.get("answer") == item["answer"] else "✗"
        survivors(a, images[i], r["toks"][i], r, i, boxes, f"{name}: {r.get('answer')} {mark}")
    plt.tight_layout(); plt.show()


def attention_by_layer(item, images, res, layers, i=0):
    """The last prompt token's attention over image i at each recorded layer, evidence circled in cyan."""
    t = res["toks"][i]
    boxes = (item.get("boxes") or [[]] * len(images))[i]
    fig, ax = plt.subplots(1, 1 + len(layers), figsize=(2.1 * (1 + len(layers)), 2.2))
    ax[0].imshow(images[i]); ax[0].axis("off"); circle(ax[0], boxes); ax[0].set_title("input", fontsize=8)
    for a, l in zip(ax[1:], layers):
        s = res["attention"][l]; sel = (s["owner"] == i).numpy()
        a.imshow(s["score"].numpy()[sel].reshape(t["grid"]), cmap="magma"); a.axis("off"); a.set_title(f"layer {l}", fontsize=8)
        circle(a, boxes, t["grid"][1] / images[i].size[0], t["grid"][0] / images[i].size[1], color="#00E5FF", pad=0.4, off=-0.5, lw=1.4)
    plt.tight_layout(); plt.show()


def stage_strip(item, images, res, i=0, name=None, ax=None):
    """One image through one method: the tokens entering the decoder, then the survivors of each stage,
    with the evidence circled. Returns the figure."""
    boxes = (item.get("boxes") or [[]] * len(images))[i]
    t = res["toks"][i]
    k = 1 + len(res["stages"])
    if ax is None:
        fig, ax = plt.subplots(1, k, figsize=(2.6 * k, 2.3), squeeze=False); ax = ax[0]
    n_in, n_all = survivors(ax[0], images[i], t, res, i, boxes, which="entering")
    ax[0].set_title(f"entering the decoder: {n_all}", fontsize=8)
    for j, st in enumerate(res["stages"]):
        survivors(ax[1 + j], images[i], t, res, i, boxes, stage=j)
        ax[1 + j].set_title(f"after layer {st['layer']}: {st['kept_per_img'][i]}", fontsize=8)
    if name:
        mark = "✓" if res.get("answer") == item.get("answer") else "✗"
        plt.suptitle(f"{name}: answer {res.get('answer')} {mark}", fontsize=10, y=1.03)
    plt.tight_layout(); plt.show()

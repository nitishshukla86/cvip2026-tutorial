"""Writes notebooks/Demorphing_handson.ipynb, one section per slide of slides/VLM_demorphing_tutorial.pptx.

  uv run python tools/make_demorph_notebook.py
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("# MLLM Representations for Facial Demorphing: hands-on")
md("""## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/nitishshukla86/cvip2026-tutorial.git sieve_lab_tutorial
cd sieve_lab_tutorial && uv sync
uv run python -m demorph_lab.download
uv run jupyter lab
```""")
code("""%matplotlib inline
import glob, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, matplotlib.pyplot as plt, torch
from demorph_lab import ArcFace, faces, morph, diffusion, metrics, colormatch as cm

af = ArcFace()                                            # face matcher: ArcFace IR-101
TAU = 0.2316                                              # its threshold at 0.1% false match rate
P = json.load(open(faces.path("paper_numbers.json")))""")

# ---------------------------------------------------------------- slide 2
md("## 1  Recovering both contributors from a single morph  *(slide 2)*\n\nParents A and B, their AMSL morph x, and ArcFace similarities.")
code("""A, B, X = faces.parent("091"), faces.parent("136"), faces.morph("amsl", "091_136")
faces.show([A, X, B], ["parent A", "morph x", "parent B"])
S = af.similarity([A, X], [A, B])
print(f"cos(A, B) = {S[0, 1]:.2f}    cos(x, A) = {S[1, 0]:.2f}    cos(x, B) = {S[1, 1]:.2f}")""")
md("OpenCV-style morphs of A and B: landmarks and pixels blended as (1 − λ)·A + λ·B.")
code("""lams = [0.1, 0.3, 0.5, 0.7, 0.9]
faces.show([A] + [morph.opencv_morph(A, B, l) for l in lams] + [B], ["A"] + [f"λ = {l}" for l in lams] + ["B"], size=1.4)""")

# ---------------------------------------------------------------- slide 3
md("## 2  Challenges in reference-free face demorphing  *(slide 3)*\n\nTrivial solution: return the morph twice.")
code("""S = af.similarity([X, X], [A, B])
for (i, j) in metrics.hungarian(S):
    print(f"output {i + 1} = x  ->  parent {'AB'[j]}: {S[i, j]:.3f}  {'match' if S[i, j] >= TAU else 'no match'}")""")
md("Trivial solution: any real face A′ has a partner B′ = 2x − A′ that blends back to x.")
code("""A2, B2 = morph.pixel_split(X, faces.parent("001"))
faces.show([X, A2, B2], ["x", "A′ (real face)", "B′ = 2x − A′"])
x_ = np.float32(faces.load(X).resize(A2.size))
print("mean |(A′ + B′)/2 − x| =", np.abs((np.float32(A2) + np.float32(B2)) / 2 - x_).mean().round(2), "(pixel values)")""")
md("Unknown morpher: the same parents under four morphing algorithms.")
code("""algs = ["amsl", "opencv", "webmorph", "stylegan"]
M4 = [faces.morph(a, "091_136") for a in algs]
S = af.similarity(M4, [A, B])
faces.show(M4, [f"{a}\\nA {s[0]:.2f} · B {s[1]:.2f}" for a, s in zip(algs, S)])""")
md("Unknown ordering: M(A, B) and M(B, A).")
code("""faces.show([faces.morph("amsl", "091_136"), faces.morph("amsl", "136_091")], ["M(A, B)", "M(B, A)"])""")

# ---------------------------------------------------------------- slide 4
md("## 3  Demorphing as conditional denoising  *(slide 4)*\n\nThe U-Net: noisy pair (6 ch) + morph (3 ch) in, predicted noise (6 ch) out, cross-attention to c.")
code("""unet = diffusion.load_unet()
cfg = unet.config
print("in", cfg.in_channels, "| out", cfg.out_channels, "| image", cfg.sample_size, "px | c dim", cfg.encoder_hid_dim,
      "-> cross-attention", cfg.cross_attention_dim, f"| {sum(p.numel() for p in unet.parameters()) / 1e6:.0f}M parameters")""")
md("Forward process on the parent pair: y_t = √ᾱ_t · y₀ + √(1 − ᾱ_t) · ε.")
code("""sched = diffusion.scheduler()
x = diffusion.to_tensor(X)
y0 = torch.cat([diffusion.to_tensor(A), diffusion.to_tensor(B)], dim=1)       # [1, 6, 256, 256]
ts = [0, 250, 500, 750, 999]
noisy = [diffusion.to_images(diffusion.add_noise(sched, y0, t)[0]) for t in ts]
faces.show([n[0] for n in noisy], [f"t = {t}" for t in ts], size=1.5)
faces.show([n[1] for n in noisy], [f"t = {t}" for t in ts], size=1.5)""")
md("One training step: predict ε from [y_t, x] and c; loss ‖ε − ε̂‖².")
code("""c, meta = diffusion.load_c("amsl_091_136_generic")
t = 500
yt, eps = diffusion.add_noise(sched, y0, t, seed=1)
with torch.no_grad():
    eps_hat = unet(torch.cat([yt, x], dim=1), t, encoder_hidden_states=c).sample
print(f"t = {t}   loss = {torch.mean((eps - eps_hat) ** 2):.4f}   (pure-noise guess: {torch.mean(eps ** 2):.4f})")""")

# ---------------------------------------------------------------- slide 5
md("## 4  Demorphing as conditional denoising: a full run  *(slide 5)*\n\nOpenCV morph 007_136: fifty steps from noise to two faces, with x and c at every step (1–3 min on a CPU).")
code("""X7, A7, B7 = faces.morph("opencv", "007_136"), faces.parent("007"), faces.parent("136")
x7, (c7, _) = diffusion.to_tensor(X7), diffusion.load_c("opencv_007_136_generic")
STEPS = 50
(o1, o2), states = diffusion.sample(unet, x7, c7, steps=STEPS, seed=0, record=True)
show_at = [0, 10, 20, 30, 40, STEPS]
fr = [diffusion.to_images(states[k]) for k in show_at]
faces.show([f[0] for f in fr], [f"step {k}" for k in show_at], size=1.5)
faces.show([f[1] for f in fr], [f"step {k}" for k in show_at], size=1.5)""")
md("The two outputs, colour-matched to the morph for display; ArcFace similarities use the raw outputs.")
code("""S = af.similarity([o1, o2], [A7, B7])
pairs = metrics.hungarian(S)
faces.show([X7, A7, B7, cm.match(o1, X7), cm.match(o2, X7)], ["morph", "parent A", "parent B", "output 1", "output 2"], size=1.4)
for i, j in pairs:
    print(f"output {i + 1} -> parent {'AB'[j]}: {S[i, j]:.3f}")""")

# ---------------------------------------------------------------- slide 6
md("## 5  Conditioning the denoising  *(slide 6)*\n\nWith text: a caption of the morph.")
code("""print(P["caption_amsl_091_136"][:330] + " …")""")
md("With multimodal embeddings: c is the MLLM's middle-layer hidden states for morph + prompt, one vector per token.")
code("""for name in ["amsl_091_136_generic", "opencv_003_010_generic", "opencv_003_010_opencv"]:
    c_, m_ = diffusion.load_c(name)
    print(f"{name:24s} c: {tuple(c_.shape)}   layer {m_['layer']} of {m_['n_layers']}   user prompt: {m_['user'][:45]}")
plt.figure(figsize=(9, 2.6))
plt.imshow(c[0, :, :128].T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
plt.xlabel("token"); plt.ylabel("feature (first 128)"); plt.title("c for the main example"); plt.colorbar(); plt.show()""")

# ---------------------------------------------------------------- slide 7
md("## 6  Why MLLM hidden states? Morph vs bona fide  *(slide 7)*\n\nMorph vs bona fide EER per family (paper; lower is better).")
code("""e = P["eer_table9"]; fam = e["families"]; w = 0.27
plt.figure(figsize=(9, 3.4))
for k, (m_, col) in enumerate([("CLIP", "#CBD1D9"), ("LLaVA-1.6", "#7D8A9C"), ("Qwen2.5-VL", "#2A78D6")]):
    plt.bar(np.arange(len(fam)) + (k - 1) * w, e[m_], w, label=m_, color=col)
plt.xticks(range(len(fam)), fam); plt.ylabel("EER (%)"); plt.legend(frameon=False); plt.show()
print({m_: round(float(np.mean(e[m_])), 1) for m_ in ["CLIP", "LLaVA-1.6", "Qwen2.5-VL"]})""")

# ---------------------------------------------------------------- slide 8
md("## 7  Why MLLM hidden states? Face-matcher geometry  *(slide 8)*\n\nThe morph–parent triangle in ArcFace space: balance and off-axis.")
code("""ex, ea, eb = af.embed([X, A, B]).numpy()
bal, off = metrics.geometry(ex, ea, eb)
print(f"balance = {bal:.3f}  (0.5 = midway between A and B)    off-axis = {off:.3f}")""")
md("Agreement with ArcFace across models (paper).")
code("""g = P["geometry_table9_arcface"]; w = 0.27
plt.figure(figsize=(7, 3.2))
for k, (m_, col) in enumerate([("CLIP", "#CBD1D9"), ("LLaVA-1.6", "#7D8A9C"), ("Qwen2.5-VL", "#2A78D6")]):
    plt.bar(np.arange(3) + (k - 1) * w, g[m_], w, label=m_, color=col)
plt.xticks(range(3), g["measures"]); plt.ylabel("agreement with ArcFace"); plt.legend(frameon=False); plt.show()
print("shape error:", g["shape_error"])""")

# ---------------------------------------------------------------- slide 9
md("## 8  Why MLLM hidden states? Steering with the prompt  *(slide 9)*\n\nSame model, generic vs OpenCV prompt (saved outputs for OpenCV morph 003_010).")
code("""X3, A3, B3 = faces.morph("opencv", "003_010"), faces.parent("003"), faces.parent("010")
for prompt in ["generic", "opencv"]:
    outs = [faces.path("outputs", "steer", prompt, f"003_010_{k}.png") for k in (1, 2)]
    S = af.similarity(outs, [A3, B3])
    pairs = sorted(metrics.hungarian(S), key=lambda p: p[1])
    faces.show([X3, A3, B3] + [cm.match(outs[i], X3) for i, _ in pairs], ["morph", "parent A", "parent B", "→ A", "→ B"], size=1.4,
               suptitle=f"{prompt} prompt:  " + "   ".join(f"{'AB'[j]} {S[i, j]:.3f} {'✓' if S[i, j] >= TAU else '✗'}" for i, j in pairs))""")
md("The two prompts give different c: one vector per prompt token.")
code("""for name in ["opencv_003_010_generic", "opencv_003_010_opencv"]:
    print(name, tuple(diffusion.load_c(name)[0].shape))""")

# ---------------------------------------------------------------- slide 10
md("## 9  Evaluation metrics  *(slide 10)*\n\nHungarian matching of the two outputs to the parents (OpenCV morph 007_136).")
code("""outs = [faces.path("outputs", "metrics", f"007_136_{k}.png") for k in (1, 2)]
faces.show([X7, A7, B7, cm.match(outs[0], X7), cm.match(outs[1], X7)], ["morph", "parent A", "parent B", "O₁", "O₂"], size=1.4)
S = af.similarity(outs, [A7, B7])
pairs = metrics.hungarian(S)
print(np.round(S, 3))
print("pairing:", [(f"O{i + 1}", "AB"[j]) for i, j in pairs], " total", round(sum(S[i, j] for i, j in pairs), 3),
      " other pairing", round(S.sum() - sum(S[i, j] for i, j in pairs), 3))""")
md("Restoration accuracy: matched parents that pass the threshold.")
code("""print(f"τ = {TAU}   RA = {metrics.restoration_accuracy(S, pairs):.2f}")""")
md("Rank-1 retrieval: each output searches the 101 gallery identities.")
code("""gal = sorted(glob.glob(faces.path("gallery", "*.jpg")))
ids = [os.path.basename(p)[:3] for p in gal]
G = af.embed(gal)
Q = af.embed(outs)
hits, top = metrics.rank1(Q, G, ids, {"007", "136"})
print("top-1:", top, " hits:", hits)
s2 = (Q[1:2] @ G.T)[0]
print("O₂ top 3:", [(ids[k], round(float(s2[k]), 3)) for k in s2.argsort(descending=True)[:3]])""")

# ---------------------------------------------------------------- slides 11-12
md("## 10  Results  *(slides 11–12)*\n\nMean restoration accuracy and rank-1 retrieval by conditioning.")
code("""ra = {k: float(np.mean(v)) for k, v in P["ra_table8_arcface_0.1fmr"].items() if k != "families"}
r1 = P["rank1_by_conditioning"]
names, cols = ["CLIP-text", "BERT", "CLIP-ViT", "Qwen"], ["#CBD1D9", "#CBD1D9", "#7D8A9C", "#2A78D6"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a_, d_, t_ in zip(ax, [ra, r1], ["restoration accuracy (%)", "rank-1 retrieval (%)"]):
    b_ = a_.bar(names, [d_[n] for n in names], color=cols)
    a_.bar_label(b_, fmt="%.1f"); a_.set_ylim(0, 100); a_.set_title(t_)
plt.tight_layout(); plt.show()""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = os.path.join(HERE, "notebooks", "Demorphing_handson.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")

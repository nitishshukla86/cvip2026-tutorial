# CVIP 2026 tutorials: hands-on notebooks

Two tutorials, one environment, everything on a CPU.

| Tutorial | Slides | Notebook |
|---|---|---|
| Token Compression for Multi-Image Vision-Language Models (SIEVE) | `slides/SIEVE_tutorial.pptx` | `notebooks/SIEVE_handson.ipynb` |
| MLLM Representations for Facial Demorphing | `slides/MLLM_demorphing_tutorial.pptx` | `notebooks/Demorphing_handson.ipynb` |

Each notebook follows its slides section by section. The multi-image notebook runs compression baselines and presents SIEVE comparisons using recorded results. The `.executed.ipynb` copies also show the outputs of the runnable exercises.

## 1. Setup (Linux, x86-64)

```bash
# 1. install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# 2. get the code and create the environment (Python 3.12, CPU-only PyTorch)
git clone https://github.com/nitishshukla86/cvip2026-tutorial.git sieve_lab_tutorial
cd sieve_lab_tutorial && uv sync
```

```bash
# 3. download the models once: Qwen3.5-0.8B for the compression baselines (~1.7 GB), demorphing models (~0.8 GB)
uv run hf download Qwen/Qwen3.5-0.8B
uv run python -m demorph_lab.download
```

```bash
# 4. start Jupyter and open a notebook in notebooks/
uv run jupyter lab
```

## 2. Layout

```
slides/          both decks (.pptx and .pdf)
notebooks/       SIEVE_handson.ipynb, Demorphing_handson.ipynb (+ executed copies)
sieve_lab/       Qwen3.5-0.8B as a step-by-step decoder; token-reduction baselines
demorph_lab/
  faces.py       bundled faces, FFHQ alignment, display
  arcface.py     ArcFace IR-101 face matcher (threshold 0.2316 at 0.1% FMR)
  morph.py       OpenCV-style landmark morphing
  diffusion.py   the demorpher: conditional DDPM U-Net, forward process, 50-step sampler
  metrics.py     Hungarian matching, restoration accuracy, rank-1 retrieval, morph-parent geometry
  colormatch.py  Reinhard colour transfer (display only)
data/
  multi/ single/ coco/       SIEVE examples (Mantis-Eval, POPE, COCO)
  demorph/
    faces/       FRLL-derived morphs used in the slides
    gallery/     101 FRLL neutral faces (parents and retrieval gallery)
    features/    the condition c (Qwen2.5-VL-7B middle-layer hidden states) for the examples
    outputs/     saved demorpher outputs for the steering and metrics examples
    models/      U-Net, ArcFace IR-101, dlib landmarks (step 3 downloads them from Hugging Face and dlib.net)
    paper_numbers.json
results/         recorded token-compression benchmark results
tools/           notebook builder and SIEVE data tools
docs/            the tutorial website (GitHub Pages)
```

## 3. Data sources

- Mantis-Eval (TIGER-Lab), Apache-2.0; POPE (Li et al., 2023) on COCO val2014; COCO val2017, CC BY 4.0.
- Face Research Lab London Set (DeBruine and Jones, 2017) and its morphs (AMSL, OpenCV, WebMorph, StyleGAN).
- ArcFace IR-101 (cvlface, WebFace4M); dlib 68-point landmark model.

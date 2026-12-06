"""Qwen3.5-0.8B as a step-by-step decoder that runs on a CPU.

The Hugging Face model is used for its weights and its vision tower. The decoder is driven one layer at a
time by `sieve_lab.loop`, so a method can read attention and remove tokens between two layers.

Qwen3.5 is a hybrid decoder. Its 24 layers repeat the pattern (linear, linear, linear, softmax):
layers 0-2 are Gated DeltaNet (linear attention) and layer 3 is ordinary softmax attention, and so on.
Only the softmax layers, 3, 7, 11, 15, 19 and 23, produce an attention matrix that a method can rank
tokens with. `QwenVL.full` lists them.
"""
import math
import os
import time

import torch
from PIL import Image

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MERGE, PATCH = 2, 32          # 16-px patches, merged 2x2: one visual token per 32x32 pixels


class QwenVL:
    """Adapter exposing what the prefill loop needs.

    max_tokens: the largest number of visual tokens one image may produce (the processor resizes
    the image to fit). 256 tokens is a 512x512 image, enough for these examples and quick on a CPU.
    """

    def __init__(self, model_id=MODEL_ID, max_tokens=256, min_tokens=64, threads=None, dtype=torch.float32, device="cpu"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        self._Cache, self._rope = DynamicCache, apply_rotary_pos_emb
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)   # "cpu" for the tutorial; "cuda:0" also works (tools/sweep.py)
        self.proc = AutoProcessor.from_pretrained(model_id)
        ip = self.proc.image_processor
        ip.size = {"shortest_edge": min_tokens * PATCH * PATCH, "longest_edge": max_tokens * PATCH * PATCH}
        t0 = time.time()
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.load_seconds = time.time() - t0
        lm = self.model.model.language_model
        self.layers, self.rot, self.norm = lm.layers, lm.rotary_emb, lm.norm
        self.head, self.embed = self.model.lm_head, lm.embed_tokens
        self.tok = self.proc.tokenizer
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.cfg = self.model.config
        tc = self.cfg.text_config
        self.H, self.Hkv, self.D = tc.num_attention_heads, tc.num_key_value_heads, tc.hidden_size
        self.L = len(self.layers)
        self.full = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
        self.img_pad = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.dtype = dtype
        self._pos3d = None
        self.cache_images = True        # reuse vision-tower output for the same PIL images (set False to time it)
        self._img_cache = {}

    def __repr__(self):
        n = sum(p.numel() for p in self.model.parameters()) / 1e9
        return (f"QwenVL({n:.2f}B parameters, {self.L} decoder layers, hidden size {self.D}, "
                f"softmax-attention layers {self.full})")

    # ------------------------------------------------------------------ vision
    @torch.no_grad()
    def image_tokens(self, images):
        """One dict per image: feats [n, D] (after the 2x2 merger), coords [n, 2] (row, col), grid (h, w)."""
        out = []
        for im in images:
            key = id(im)
            if self.cache_images and key in self._img_cache and self._img_cache[key][0] is im:
                out.append(self._img_cache[key][1]); continue
            src, im = im, im.convert("RGB")
            w, h = im.size
            if min(w, h) < PATCH:
                r = PATCH / min(w, h)
                im = im.resize((max(PATCH, math.ceil(w * r)), max(PATCH, math.ceil(h * r))), Image.BICUBIC)
            b = self.proc.image_processor(images=[im], return_tensors="pt")
            thw = b["image_grid_thw"]
            f = self.model.model.get_image_features(b["pixel_values"].to(self.device, self.dtype), thw.to(self.device))
            f = getattr(f, "pooler_output", f)
            f = f[0] if isinstance(f, (list, tuple)) else f
            gh, gw = int(thw[0, 1]) // MERGE, int(thw[0, 2]) // MERGE
            rr, cc = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
            out.append({"feats": f.reshape(gh * gw, -1), "coords": torch.stack([rr.flatten(), cc.flatten()], 1).float(),
                        "grid": (gh, gw), "size": (gw * PATCH, gh * PATCH)})
            if self.cache_images:
                if len(self._img_cache) > 64:
                    self._img_cache.clear()
                self._img_cache[key] = (src, out[-1])
        return out

    # ------------------------------------------------------------------ prompt
    def prompt_ids(self, n_images, question, prefix=""):
        q = question.replace("<image>", "").strip()
        conv = [{"role": "user", "content": [*[{"type": "image"}] * n_images, {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True) + prefix
        return self.tok(text, return_tensors="pt")["input_ids"][0]

    def build(self, ids, feats, coords):
        """Splice each image's (possibly reduced) tokens in place of its <|image_pad|> run."""
        out_ids, owner, crd, k = [], [], [], 0
        for t in ids.tolist():
            if t == self.img_pad:
                if k < len(feats):
                    m = feats[k].shape[0]
                    out_ids += [self.img_pad] * m; owner += [k] * m; crd += coords[k].tolist(); k += 1
                continue                         # the processor-free template has one pad per image
            out_ids.append(t); owner.append(-1); crd.append([-1.0, -1.0])
        ids = torch.tensor(out_ids)[None]
        owner, crd = torch.tensor(owner), torch.tensor(crd)
        self._pos3d = self.pos_table(owner, crd)
        emb = self.embed(ids.to(self.device)).clone()
        emb[0, owner >= 0] = torch.cat(feats).to(emb.dtype)
        return emb, owner, crd

    @staticmethod
    def pos_table(owner, coords):
        """Multimodal rotary positions [3, T]. Text takes (t, t, t); an image block takes
        (start, start + row, start + col), with rows and columns renumbered over the tokens that
        are present, so the table stays valid after an image has been pooled or pruned."""
        T = len(owner)
        pos = torch.zeros(3, T, dtype=torch.long)
        cur = i = 0
        while i < T:
            j = i
            if owner[i] < 0:
                while j < T and owner[j] < 0:
                    j += 1
                pos[:, i:j] = torch.arange(j - i) + cur
                cur += j - i
            else:
                while j < T and owner[j] == owner[i]:
                    j += 1
                c = coords[i:j]
                ri = torch.searchsorted(torch.unique(c[:, 0]), c[:, 0].contiguous())
                ci = torch.searchsorted(torch.unique(c[:, 1]), c[:, 1].contiguous())
                pos[0, i:j] = cur
                pos[1, i:j] = cur + ri
                pos[2, i:j] = cur + ci
                cur += int(max(ri.max(), ci.max())) + 1
            i = j
        return pos

    def _p3(self, pos):
        T = self._pos3d.shape[1]
        p = self._pos3d[:, pos.clamp(max=T - 1)]
        return (p + (pos - (T - 1)).clamp(min=0)[None, :]).unsqueeze(1).to(self.device)

    # ------------------------------------------------------------------ decoder, one layer at a time
    def new_cache(self):
        return self._Cache(config=self.cfg)

    def run_layer(self, i, h, pos, cache):
        if getattr(self, "_pe_for", None) is not pos:
            self._pe_for, self._pe = pos, self.rot(h, self._p3(pos))
        h = self.layers[i](h, position_embeddings=self._pe, attention_mask=None, position_ids=None,
                           past_key_values=cache, use_cache=True)
        return h[0] if isinstance(h, tuple) else h

    def attn_rows(self, i, h_in, q_idx, pos):
        """Softmax attention rows [heads, len(q_idx), T] of softmax layer i, recomputed from its input."""
        layer = self.layers[i]
        if i not in self.full:
            raise ValueError(f"layer {i} is linear attention; attention can only be read at {self.full}")
        sa = layer.self_attn
        x = layer.input_layernorm(h_in)
        T, hd = x.shape[1], sa.head_dim
        cos, sin = self.rot(x, self._p3(pos))
        q = sa.q_proj(x).view(1, T, self.H, 2 * hd)[..., :hd]          # drop the per-head output gate
        q = sa.q_norm(q).transpose(1, 2)
        k = sa.k_norm(sa.k_proj(x).view(1, T, self.Hkv, hd)).transpose(1, 2)
        q, k = self._rope(q, k, cos, sin)
        q = q[:, :, q_idx]
        k = k.repeat_interleave(self.H // self.Hkv, dim=1)
        logits = (q.float() @ k.float().transpose(-1, -2)) * sa.scaling
        causal = q_idx[:, None] < torch.arange(T)[None]
        return logits.masked_fill(causal[None, None].to(logits.device), float("-inf")).softmax(-1)[0]

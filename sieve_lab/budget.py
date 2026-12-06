"""Budget arithmetic: the depth-averaged budget, the prefix cost, per-layer token profiles, and FLOPs.

The paper compares methods at a *depth-averaged* budget B:

    (1/L) * sum_l n_l = B * n

where n is the number of visual tokens of the uncompressed model and n_l the number alive at layer l.
A method that keeps everything until layer 20 and one that prunes at layer 2 do very different amounts
of work, even if they end with the same number of tokens; the depth average is what makes them comparable.
"""
import math


def profile(spec, n, N, L, per_image=None):
    """Visual tokens at each of the L layers that `spec` would produce, without running the model.
    per_image: tokens of each image (defaults to n split evenly). Pooling is simulated by rounding,
    so this can differ from a real run by a token or two per image."""
    method = spec(n, N) if callable(spec) else spec
    if method is None:
        return None
    per_image = per_image or [n // N] * N
    cur = sum(max(1, round(method["frac"] * k)) for k in per_image) if method.get("pre") else n
    stages = {s["layer"]: s["keep"] for s in method.get("schedule", ())}
    out = []
    for l in range(L):
        out.append(cur)
        if l in stages:
            cur = min(cur, stages[l])
    return out


def depth_average(prof):
    return sum(prof) / len(prof)


def prefix_cost(first_layer, L, B):
    """Share of the budget used before the first cut: every token runs through layers 0..first_layer
    at full width, so the prefix alone costs (first_layer + 1) / (B L) of the budget. Above 1, no
    schedule that waits until `first_layer` can meet budget B."""
    return (first_layer + 1) / (B * L)


def min_feasible_budget(first_layer, L):
    """The smallest B a method that first cuts after `first_layer` can meet (the prefix alone)."""
    return (first_layer + 1) / L


def layer_flops(m, T, layer):
    """Approximate forward FLOPs of one decoder layer over a sequence of T tokens: two FLOPs per
    weight per token (projections and MLP), plus the T^2 attention products on softmax layers.
    Linear-attention layers cost O(T) beyond their weights; that small term is left out."""
    P = sum(p.numel() for p in m.layers[layer].parameters())
    f = 2 * P * T
    if layer in m.full:
        sa = m.layers[layer].self_attn
        f += 4 * T * T * m.H * sa.head_dim
    return f


def prefill_flops(m, seq_len):
    """Total prefill FLOPs for the per-layer sequence lengths a run recorded (res['seq_len'])."""
    return sum(layer_flops(m, T, l) for l, T in enumerate(seq_len))


def tokens_for_images(N, tokens_per_image=256):
    """Visual tokens for N images at a fixed resolution."""
    return N * tokens_per_image


def round_up(x, k):
    return int(math.ceil(x / k) * k)

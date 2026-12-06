"""Display-only colour matching for demorpher outputs (Reinhard et al., 2001, in CIELAB).

The model's outputs carry a colour cast; for the slides each output is matched to its input morph: per-channel mean and
std in CIELAB, measured on the central face region of both images, are transferred to the output. Identity scores are
always computed on the raw outputs, never on these display copies.

    from colormatch import match
    img = match(output, morph)            # PIL images, paths or bytes -> PIL RGB image (same size as output)
"""
import io

import numpy as np
from PIL import Image

_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_W = np.array([0.95047, 1.0, 1.08883])


def _load(x):
    if isinstance(x, Image.Image):
        return x.convert('RGB')
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x)).convert('RGB')
    return Image.open(x).convert('RGB')


def _to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ _M.T / _W
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _W
    c = xyz @ np.linalg.inv(_M).T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c * 255, 0, 255)


def _centre(a, frac=0.6):
    h, w = a.shape[:2]
    dh, dw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return a[dh:h - dh, dw:w - dw].reshape(-1, 3)


def stats(img):
    lab = _to_lab(np.asarray(_load(img), np.float64))
    c = _centre(lab)
    return c.mean(0), c.std(0) + 1e-6


def transfer(src_stats, ref_stats):
    """Per-channel affine map in Lab taking src statistics to ref statistics."""
    (ms, ss), (mr, sr) = src_stats, ref_stats
    return lambda lab: (lab - ms) / ss * sr + mr


def apply(img, fn):
    lab = _to_lab(np.asarray(_load(img), np.float64))
    return Image.fromarray(_to_rgb(fn(lab)).astype(np.uint8))


def match(output, reference):
    return apply(output, transfer(stats(output), stats(reference)))


def to_bytes(img):
    b = io.BytesIO()
    img.save(b, 'PNG')
    return b.getvalue()

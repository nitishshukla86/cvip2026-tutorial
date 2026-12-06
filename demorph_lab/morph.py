"""OpenCV-style landmark morphing: landmarks (1 - λ)·A + λ·B, Delaunay piecewise-affine warp, cross-dissolve."""
import cv2
import numpy as np
import PIL.Image
from scipy.spatial import Delaunay

from . import faces


def _points(img):
    h, w = img.shape[:2]
    border = np.array([[0, 0], [w / 2, 0], [w - 1, 0], [w - 1, h / 2], [w - 1, h - 1], [w / 2, h - 1], [0, h - 1], [0, h / 2]])
    return np.vstack([faces.landmarks(PIL.Image.fromarray(img)), border])


def warp(img, src, dst):
    """Piecewise-affine warp of img from landmark set src onto dst."""
    out = np.zeros_like(img, np.float32)
    for t in Delaunay(dst).simplices:
        s, d = np.float32(src[t]), np.float32(dst[t])
        x, y, w, h = cv2.boundingRect(d)
        if w == 0 or h == 0:
            continue
        m = cv2.getAffineTransform(s, np.float32(d - [x, y]))
        patch = cv2.warpAffine(np.float32(img), m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = np.zeros((h, w, 3), np.float32)
        cv2.fillConvexPoly(mask, np.int32(d - [x, y]), (1, 1, 1), cv2.LINE_AA)
        roi = out[y:y + h, x:x + w]
        hh, ww = roi.shape[:2]
        roi[:] = roi * (1 - mask[:hh, :ww]) + patch[:hh, :ww] * mask[:hh, :ww]
    return out


def opencv_morph(a, b, lam=0.5):
    """Morph two faces with weight lam on b."""
    A = np.asarray(faces.load(a))
    B = np.asarray(faces.load(b).resize((A.shape[1], A.shape[0])))
    pa, pb = _points(A), _points(B)
    p = (1 - lam) * pa + lam * pb
    m = (1 - lam) * warp(A, pa, p) + lam * warp(B, pb, p)
    return PIL.Image.fromarray(np.uint8(np.clip(m, 0, 255)))


def pixel_split(x, a_other):
    """A real face A' warped onto the morph, and B' = 2x - A': the pair blends back to x exactly."""
    X = np.asarray(faces.load(x))
    A = np.asarray(faces.load(a_other).resize((X.shape[1], X.shape[0])))
    a_w = warp(A, _points(A), _points(X))
    b = np.clip(2 * np.float32(X) - a_w, 0, 255)
    return PIL.Image.fromarray(np.uint8(np.clip(a_w, 0, 255))), PIL.Image.fromarray(np.uint8(b))

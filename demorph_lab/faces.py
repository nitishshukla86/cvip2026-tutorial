"""Bundled faces, FFHQ alignment (as used for every face-matcher score in the tutorial) and display helpers."""
import glob
import os

import numpy as np
import PIL.Image
import scipy.ndimage

DATA = os.environ.get("DEMORPH_LAB_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "demorph"))
PREDICTOR = os.path.join(DATA, "models", "shape_predictor_68_face_landmarks.dat")
PORTRAIT = 331 / 253                                     # height / width of the FRLL crops

_det = _pred = None


def path(*p):
    return os.path.join(DATA, *p)


def parent(identity):
    """FRLL neutral photo of an identity, e.g. '091'."""
    return glob.glob(path("gallery", f"{identity}_*"))[0]


def morph(family, pair):
    """Bundled morph, e.g. morph('amsl', '091_136')."""
    return path("faces", f"morph_{family}_{pair}.jpg")


def load(x):
    if isinstance(x, PIL.Image.Image):
        return x.convert("RGB")
    return PIL.Image.open(x).convert("RGB")


def detector():
    global _det, _pred
    if _pred is None:
        import dlib
        _det, _pred = dlib.get_frontal_face_detector(), dlib.shape_predictor(PREDICTOR)
    return _det, _pred


def landmarks(img):
    """68 dlib landmarks (x, y) of the first face in an image."""
    det, pred = detector()
    a = np.asarray(load(img))
    d = det(a, 1)
    if not d:
        raise ValueError("no face detected")
    return np.array([[q.x, q.y] for q in pred(a, d[0]).parts()], np.float64)


def align(x, size=256):
    """FFHQ-style alignment to a square crop with a white border (same recipe for all scores in the slides)."""
    img = load(x)
    try:
        lm = landmarks(img)
    except ValueError:
        s = min(img.size)
        return img.crop(((img.width - s) // 2, (img.height - s) // 2, (img.width + s) // 2, (img.height + s) // 2)).resize((size, size), PIL.Image.LANCZOS)
    eye_l, eye_r = lm[36:42].mean(0), lm[42:48].mean(0)
    eye_avg, eye_to_eye = (eye_l + eye_r) * 0.5, eye_r - eye_l
    mouth_avg = (lm[48] + lm[54]) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x_ = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x_ /= np.hypot(*x_)
    x_ *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y_ = np.flipud(x_) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x_ - y_, c - x_ + y_, c + x_ + y_, c + x_ - y_])
    qsize = np.hypot(*x_) * 2
    shrink = int(np.floor(qsize / size * 0.5))
    if shrink > 1:
        img = img.resize((int(np.rint(img.size[0] / shrink)), int(np.rint(img.size[1] / shrink))), PIL.Image.LANCZOS)
        quad /= shrink
        qsize /= shrink
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0), min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]
    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0), max(pad[2] - img.size[0] + border, 0), max(pad[3] - img.size[1] + border, 0))
    if max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        arr = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "constant", constant_values=255.0)
        img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(arr), 0, 255)), "RGB")
        quad += pad[:2]
    return img.transform((size, size), PIL.Image.QUAD, (quad + 0.5).flatten(), PIL.Image.BILINEAR)


def show(images, titles=None, size=1.8, portrait=True, suptitle=None):
    """One row of faces; model outputs (square) are shown at the dataset's portrait shape."""
    import matplotlib.pyplot as plt
    n = len(images)
    fig, ax = plt.subplots(1, n, figsize=(size * n, size * (PORTRAIT if portrait else 1) + 0.4))
    ax = np.atleast_1d(ax)
    for k, im in enumerate(images):
        ax[k].imshow(load(im))
        ax[k].set_aspect("auto")
        ax[k].axis("off")
        if titles:
            ax[k].set_title(titles[k], fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.show()

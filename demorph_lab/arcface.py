"""ArcFace IR-101 (cvlface, WebFace4M) as the face matcher: aligned 256 px faces in, L2-normalised 512-d embeddings out."""
import importlib
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import faces

THRESHOLD = 0.2316                                        # cosine similarity at 0.1% false match rate


class ArcFace:
    def __init__(self, device="cpu"):
        root = faces.path("models", "arcface")
        cwd, self.device = os.getcwd(), device
        shadow = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "models" or k.startswith("models.")}
        os.chdir(root)
        sys.path.insert(0, root)
        try:
            w = importlib.import_module("wrapper")
            self.model = w.CVLFaceRecognitionModel(w.ModelConfig()).eval().to(device)
        finally:
            os.chdir(cwd)
            sys.path.remove(root)
            sys.modules.pop("wrapper", None)
            for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
                del sys.modules[k]
            sys.modules.update(shadow)

    @torch.no_grad()
    def embed(self, images, aligned=False, batch=64):
        """images: paths or PIL images; aligned=True skips alignment (already 256 px aligned crops)."""
        out = []
        for i in range(0, len(images), batch):
            ims = [faces.load(x) if aligned else faces.align(x) for x in images[i:i + batch]]
            x = torch.stack([torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1).permute(2, 0, 1) for im in ims])
            o = self.model(F.interpolate(x, size=112, mode="bilinear", align_corners=False).to(self.device))
            out.append(F.normalize(o[0] if isinstance(o, (tuple, list)) else o, dim=1).cpu())
        return torch.cat(out)

    def similarity(self, a, b):
        """Cosine similarity matrix between two lists of faces."""
        return (self.embed(a) @ self.embed(b).T).numpy()

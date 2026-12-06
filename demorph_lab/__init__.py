"""demorph-lab: hands-on single-image face demorphing with MLLM conditioning (CVIP 2026 tutorial), CPU-only."""
from . import colormatch, diffusion, faces, metrics, morph
from .arcface import ArcFace
from .faces import DATA

__version__ = "0.1.0"
__all__ = ["ArcFace", "DATA", "colormatch", "diffusion", "faces", "metrics", "morph"]

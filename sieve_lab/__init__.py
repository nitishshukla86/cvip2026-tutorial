"""sieve_lab: visual-token reduction for vision-language models, on a CPU.

A teaching companion to the paper "SIEVE: Preserving Cross-Image Evidence via Depth-Aware Token
Compression". It runs Qwen3.5-0.8B layer by layer so that any method (VisionZip, DivPrune, FastV,
PyramidDrop, SparseVLM, SIEVE) can read attention and remove tokens between layers, at a matched
depth-averaged budget.
"""
from . import analysis, budget, data, loop, methods, viz
from .model import QwenVL

__version__ = "0.1.0"
__all__ = ["QwenVL", "analysis", "budget", "data", "loop", "methods", "viz"]

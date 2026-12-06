"""sieve_lab: visual-token reduction for vision-language models, on a CPU.

A teaching companion to the paper "SIEVE: Preserving Cross-Image Evidence via Depth-Aware Token
Compression". It runs Qwen3.5-0.8B layer by layer to compare compression baselines at a matched depth-averaged budget. The tutorial presents SIEVE results from recorded runs.
"""
from . import analysis, budget, data, loop, methods, viz
from .model import QwenVL

__version__ = "0.1.0"
__all__ = ["QwenVL", "analysis", "budget", "data", "loop", "methods", "viz"]

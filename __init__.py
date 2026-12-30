"""Benchmark knockoff generators, with the same fit/generate interface as DiffusionKnockoff."""
from .autoencoder import AutoencoderKnockoff
from .gan import GANKnockoff
from .gaussian import GaussianKnockoff

__all__ = ["AutoencoderKnockoff", "GANKnockoff", "GaussianKnockoff"]

"""Lenses used only for research: they return more than ten tokens, so filters can be tried offline.

Not part of the entry. scan.py ships this module to NDIF with each request.
"""

import torch


def logit_top100(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """The starter logit lens, unchanged, but its top 100 tokens."""
    scores = model.lm_head(model.model.language_model.norm(h))
    return scores.float().topk(100).indices

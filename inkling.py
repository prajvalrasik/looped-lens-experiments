"""Local pieces of Inkling 2 Mini that a lens needs, from research/weights/ (fetch_weights.py).

Facts this relies on, from transformers' modeling_inkling2_loop.py (5.24.0):

- 48 layer visits: layers 0-5 once, 6-17 three times, 18-23 once. Layers 0, 6, 12 and 18 start
  a block (layer % 6 == 0).
- A block set aside is exactly the running state entering a block-boundary visit, so the
  block_states the leaderboard hands a lens at a visit are the running states h entering earlier
  boundary visits: BLOCK_SOURCES[visit] lists which. Passes 2 and 3 restart from the states after
  layer 5, so h at visits 18 and 30 equals h at visit 6.
- The output: lm_head(norm(final_input(blocks, h_out))), lm_head = the unembedding's first
  200,058 rows (the checkpoint pads to 201,024 and the loader drops the rest), norm a weighted
  RMSNorm (eps 1e-6), logits softcapped by 30 * tanh(x / 30), which keeps their order.
- A layer reads a mix of the blocks and h: softmax over the RMS-normalized states of their dot
  products with the layer's own query, scaled by 1/sqrt(2304), applied to the normalized states.
  attn_queries.i belongs to layer i + 1 (layer 0 has none); mlp_queries.i to layer i. The
  full-attention layers (5, 11, 17, 23) have three attention-input queries, [3, hidden]: separate
  mixes for the attention's queries, keys and values. The others use sliding-window attention.
"""

from __future__ import annotations

from pathlib import Path

import torch

WEIGHTS = Path(__file__).parent / "weights" / "inkling_head.safetensors"
HIDDEN = 2304
VOCAB = 200058  # unpadded_vocab_size
SOFTCAP = 30.0
EPS = 1e-6
N_VISITS = 48
BOUNDARY_VISITS = (0, 6, 12, 18, 24, 30, 36, 42)


def physical_layer(visit: int) -> int:
    if visit < 6:
        return visit
    if visit < 42:
        return 6 + (visit - 6) % 12
    return visit - 24


def _block_sources() -> list[list[int]]:
    out, blocks = [], []
    for visit in range(N_VISITS):
        if visit in (18, 30):  # passes 2 and 3 restart from the states after the prelude
            blocks = [0]
        out.append(list(blocks))
        if visit in BOUNDARY_VISITS:
            blocks = blocks + [visit]
    return out


BLOCK_SOURCES = _block_sources()


def blocks_at(h_all: torch.Tensor, visit: int) -> torch.Tensor:
    """The block_states a lens is given at `visit`, from the running states of all 48 visits.
    h_all is [..., 48, hidden]; the result is [..., blocks, hidden]."""
    return h_all[..., BLOCK_SOURCES[visit], :]


def rms(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


class Head:
    """The final norm, the unembedding and the mixing queries, on one device."""

    def __init__(self, device: str = "cpu", dtype: torch.dtype = torch.float32):
        from safetensors import safe_open

        with safe_open(str(WEIGHTS), framework="pt") as f:
            self.unembed = f.get_tensor("model.llm.unembed.weight")[:VOCAB].to(device=device, dtype=dtype)
            self.norm_weight = f.get_tensor("model.llm.norm.weight").to(device)
            self.output_query = f.get_tensor("model.llm.attn_res.output_query").float().to(device)
            self.attn_query = {i + 1: f.get_tensor(f"model.llm.attn_res.attn_queries.{i}").float().to(device) for i in range(23)}
            self.mlp_query = {i: f.get_tensor(f"model.llm.attn_res.mlp_queries.{i}").float().to(device) for i in range(24)}
        self.device, self.dtype = device, dtype

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        """The model's final norm, rounded to bf16 as the model does."""
        return (self.norm_weight.float() * rms(x)).to(torch.bfloat16)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Unembedding of already-normalized states, in this head's dtype (no softcap)."""
        return x.to(self.unembed.dtype) @ self.unembed.T

    def logit_lens(self, h: torch.Tensor, k: int = 10) -> torch.Tensor:
        """The starter lens: top-k of lm_head(norm(h))."""
        return self.logits(self.norm(h.to(self.device))).float().topk(k, dim=-1).indices

    def mix(self, blocks: torch.Tensor, h: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """The model's block mix for one query: blocks [..., n, hidden], h [..., hidden]."""
        stacked = rms(torch.cat([blocks.float(), h.float().unsqueeze(-2)], dim=-2))
        weights = torch.softmax(stacked @ query / HIDDEN ** 0.5, dim=-1)
        return (weights.unsqueeze(-1) * stacked).sum(-2)

    def layer_input(self, h_all: torch.Tensor, visit: int) -> torch.Tensor:
        """What the attention of the visit's layer reads: its own mix of the blocks and h (for a
        full-attention layer, the mix its values are made from)."""
        layer = physical_layer(visit)
        h = h_all[..., visit, :]
        if layer == 0:
            return h.float()
        query = self.attn_query[layer]
        return self.mix(blocks_at(h_all, visit), h, query[2] if query.ndim == 2 else query)

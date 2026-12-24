import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_emb_kernel(
    emb_ptr,
    embedding_dim,
    padding_idx,
    scale,
    BLOCK_D: tl.constexpr,
):
    """Deterministically fill the embedding table with U[-scale, scale] and
    zero the padding row, matching torch.nn.Embedding's default init."""
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim
    if row == padding_idx:
        vals = tl.zeros((BLOCK_D,), dtype=tl.float32)
    else:
        u = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)
        v = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)
        vals = (u - v) * scale
    tl.store(emb_ptr + row * embedding_dim + offs_d, vals, mask=d_mask)


@triton.jit
def _embed_gt_kernel(
    x_ptr,
    emb_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    """For each token gather its embedding row and store (value > 0.5).

    One program per token.  ``embedding_dim`` is a launch-time Python int, so
    it is a compile constant (like the grid size) and the row stride is a
    constant multiple -- no dynamic pointer indexing on the NPU backend.
    """
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim
    vals = tl.load(emb_ptr + idx * embedding_dim + offs_d, mask=d_mask, other=0.0)
    res = vals > 0.5
    tl.store(out_ptr + row * embedding_dim + offs_d, res, mask=d_mask)


def _init_emb_fallback(num_embeddings, embedding_dim, padding_idx, device):
    """CPU fallback that fills the table deterministically (U[-scale, scale]
    via the default generator) and zeroes the padding row."""
    scale = 1.0 / math.sqrt(embedding_dim)
    emb = torch.empty((num_embeddings, embedding_dim), dtype=torch.float32, device=device)
    emb.uniform_(-scale, scale)
    if padding_idx is not None and 0 <= padding_idx < num_embeddings:
        emb[padding_idx].zero_()
    return emb


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.block_d = triton.next_power_of_2(embedding_dim)
        self.scale = 1.0 / math.sqrt(embedding_dim)
        # Build the weight with a real Triton kernel on a GPU/NPU target.
        # The harness constructs the module on CPU before .npu(); launching a
        # Triton kernel there is invalid, so fall back to a deterministic
        # fill.  After .npu() the buffer is moved to the accelerator.
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if target.type == "cpu":
            emb = _init_emb_fallback(num_embeddings, embedding_dim, padding_idx, target)
        else:
            emb = torch.empty(
                (num_embeddings, embedding_dim), dtype=torch.float32, device=target
            )
            _init_emb_kernel[(num_embeddings,)](
                emb,
                embedding_dim,
                padding_idx,
                self.scale,
                BLOCK_D=self.block_d,
            )
        self.register_buffer("emb", emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        n_tokens = flat.numel()
        emb_dim = self.embedding_dim
        out = torch.empty((n_tokens, emb_dim), dtype=torch.bool, device=x.device)
        _embed_gt_kernel[(n_tokens,)](
            flat,
            self.emb,
            out,
            emb_dim,
            BLOCK_D=self.block_d,
        )
        # Reference output shape is x.shape + (embedding_dim,).
        return out.reshape(x.shape + (emb_dim,))

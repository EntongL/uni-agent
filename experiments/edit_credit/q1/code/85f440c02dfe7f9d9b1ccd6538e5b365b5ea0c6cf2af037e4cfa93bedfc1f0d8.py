import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gather_all_kernel(
    idx_ptr,
    w_ptr,
    out_ptr,
    batch_size,
    E: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    b_start = tl.program_id(0) * BLOCK_B
    b_mask = b_start + tl.arange(0, BLOCK_B) < batch_size
    bidx = tl.load(idx_ptr + b_start + tl.arange(0, BLOCK_B), mask=b_mask, other=0)
    nz = tl.zeros((BLOCK_B,), dtype=tl.int32)
    for e0 in tl.static_range(0, E, BLOCK_E):
        eb = e0 + tl.arange(0, BLOCK_E)
        emask = (eb < E)[None, :]
        vals = tl.load(w_ptr + bidx[:, None] * E + eb[None, :],
                       mask=b_mask[:, None] & emask, other=0.0)
        nz += tl.sum((vals != 0).to(tl.int32), axis=1)
    res = (nz > 0).to(tl.int8)
    tl.store(out_ptr + b_start + tl.arange(0, BLOCK_B), res, mask=b_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.embed = F.embedding
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        w = self.weight
        batch_size = x.shape[0]
        E = self.embedding_dim
        buf = torch.empty(batch_size, dtype=torch.int8, device=x.device)
        BLOCK_B = _next_pow2(batch_size)
        BLOCK_E = min(128, _next_pow2(E))
        grid = (triton.cdiv(batch_size, BLOCK_B),)
        _gather_all_kernel[grid](x, w, buf, batch_size,
                                 E=E, BLOCK_B=BLOCK_B, BLOCK_E=BLOCK_E)
        return buf.view(torch.bool)

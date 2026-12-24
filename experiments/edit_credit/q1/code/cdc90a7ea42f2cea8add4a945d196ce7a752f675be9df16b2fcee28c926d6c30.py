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
    embedding_dim,
    BLOCK_B: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    b_start = tl.program_id(0) * BLOCK_B
    b_mask = b_start + tl.arange(0, BLOCK_B) < batch_size
    bidx = tl.load(idx_ptr + b_start + tl.arange(0, BLOCK_B), mask=b_mask, other=0)
    for e0 in tl.static_range(0, embedding_dim, BLOCK_E):
        eb = e0 + tl.arange(0, BLOCK_E)
        vals = tl.load(w_ptr + bidx[:, None] * embedding_dim + eb[None, :],
                       mask=b_mask[:, None], other=0.0)
        nz = (vals != 0).to(tl.int32)
        acc = tl.max(tl.sum(nz, axis=1), 0)
        out_ptr[b_start + tl.arange(0, BLOCK_B)] = acc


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
        D = self.embedding_dim
        out = torch.empty(batch_size, dtype=torch.bool, device=x.device)
        BLOCK_B = _next_pow2(batch_size)
        BLOCK_E = min(128, _next_pow2(D))
        grid = (triton.cdiv(batch_size, BLOCK_B),)
        _gather_all_kernel[grid](x, w, out, batch_size, D,
                                 BLOCK_B=BLOCK_B, BLOCK_E=BLOCK_E)
        return out

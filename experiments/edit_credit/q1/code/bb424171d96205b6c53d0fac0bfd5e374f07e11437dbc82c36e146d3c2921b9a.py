import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_reduce_kernel(W_ptr, idx_ptr, rsum_ptr, B, D, BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    row_mask = rows < B
    idx = tl.load(idx_ptr + rows, mask=row_mask, other=0)
    w_ptrs = W_ptr + idx[:, None] * D + d[None, :]
    w = tl.load(w_ptrs, mask=row_mask[:, None], other=0.0)
    nz = (w != 0.0).to(tl.int32)
    tl.store(rsum_ptr + rows, tl.sum(nz, axis=1), mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        B = x.numel()
        D = self.embedding_dim
        BM = min(64, max(1, B))
        BD = max(16, triton.next_power_of_2(D))
        rsum = torch.empty((B,), dtype=torch.int32, device=x.device)
        grid = (triton.cdiv(B, BM),)
        _emb_reduce_kernel[grid](self.weight, x, rsum, B, D, BM=BM, BD=BD)
        nz = rsum.to(torch.int32).reshape(B, 1).eq(D).to(torch.int8).reshape(B)
        out = (nz.sum().reshape(1) == B).reshape(1)
        return out

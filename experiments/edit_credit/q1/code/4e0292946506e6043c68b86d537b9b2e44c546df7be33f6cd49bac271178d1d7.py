import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_all_kernel(W_ptr, idx_ptr, out_ptr, B, D, BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    row_mask = rows < B
    idx = tl.load(idx_ptr + rows, mask=row_mask, other=0)
    w_ptrs = W_ptr + idx[:, None] * D + d[None, :]
    w = tl.load(w_ptrs, mask=row_mask[:, None], other=0.0)
    vals = w != 0.0
    row_ok = tl.min(tl.where(vals, 1, 0), axis=1)
    tl.store(out_ptr + rows, row_ok.to(tl.int8), mask=row_mask)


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
        emb_all = torch.empty((B,), dtype=torch.int8, device=x.device)
        grid = (triton.cdiv(B, BM),)
        _emb_all_kernel[grid](self.weight, x, emb_all, B, D, BM=BM, BD=BD)
        all_scalar = torch.all(emb_all != 0)
        return all_scalar

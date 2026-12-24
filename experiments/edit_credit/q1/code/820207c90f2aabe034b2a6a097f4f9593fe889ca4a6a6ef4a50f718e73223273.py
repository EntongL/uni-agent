import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(W_ptr, idx_ptr, E_ptr, D, BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    idx = tl.load(idx_ptr + rows)
    w = tl.load(W_ptr + idx[:, None] * D + d[None, :])
    tl.store(E_ptr + rows[:, None] * D + d[None, :], w)


@triton.jit
def _row_all_kernel(E_ptr, R_ptr, D, BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    e = tl.load(E_ptr + rows[:, None] * D + d[None, :])
    nz = (e != 0.0).to(tl.int32)
    tl.store(R_ptr + rows, tl.sum(nz, axis=1))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.zeros(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        B = x.numel()
        D = self.embedding_dim
        BM = min(64, max(1, B))
        BD = max(16, triton.next_power_of_2(D))
        grid = (triton.cdiv(B, BM),)
        W = self.weight.detach()
        E = torch.empty((B, D), device=x.device, dtype=W.dtype)
        R = torch.empty((B,), device=x.device, dtype=torch.int32)
        _emb_gather_kernel[grid](W, x, E, D, BM=BM, BD=BD)
        _row_all_kernel[grid](E, R, D, BM=BM, BD=BD)
        nz = R.to(torch.int32).eq(D)
        row_bool = nz.to(torch.int8).to(torch.bool).reshape(B)
        return row_bool

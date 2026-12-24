import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, N, IDX,
                             BLOCK_M: tl.constexpr, BLOCK_IDX: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row < M
    idx = tl.load(Indices + tl.arange(0, BLOCK_IDX))
    idx_mask = tl.arange(0, BLOCK_IDX) < IDX
    idx = tl.where(idx_mask, idx, 0)
    vals = tl.load(X + row[:, None] * N + idx[None, :],
                   mask=row_mask[:, None] & idx_mask[None, :],
                   other=float('inf'))
    result = tl.min(vals, axis=1)
    tl.store(Out + row, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = x.shape[1]
        IDX = indices.shape[0]
        BLOCK_M = 16
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _index_select_min_kernel[grid](
            x, indices, out, M, N, IDX,
            BLOCK_M=BLOCK_M, BLOCK_IDX=IDX,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, K, IDX_N,
                             BLOCK_M: tl.constexpr, BLOCK_IDX: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    x_row = X + row * K
    idx_offs = tl.arange(0, BLOCK_IDX)
    mask = idx_offs < IDX_N
    cols = tl.load(Indices + idx_offs, mask=mask, other=0)
    vals = tl.load(x_row + cols, mask=mask, other=float('inf'))
    result = tl.min(vals)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        M = x.shape[0]
        K = x.shape[1]
        IDX_N = indices.shape[0]
        BLOCK_IDX = triton.next_power_of_2(IDX_N)
        grid = (M,)
        _index_select_min_kernel[grid](
            x, indices, out, M, K, IDX_N,
            BLOCK_M=1, BLOCK_IDX=BLOCK_IDX,
            num_warps=1,
        )
        return out

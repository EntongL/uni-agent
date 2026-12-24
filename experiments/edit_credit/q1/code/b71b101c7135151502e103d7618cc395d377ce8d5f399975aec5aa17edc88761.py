import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(x_ptr, indices_ptr, out_ptr, M, N, IDX, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M
    # load index vector
    idx = tl.load(indices_ptr + tl.arange(0, BLOCK_I))
    idx = tl.minimum(idx, N - 1)
    # gather columns: shape [BLOCK_M, BLOCK_I]
    col = x_ptr + m[:, None] * N + idx[None, :]
    vals = tl.load(col, mask=m_mask[:, None], other=float('inf'))
    result = tl.min(vals, axis=1)
    tl.store(out_ptr + m, result, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = x.shape[1]
        IDX = indices.shape[0]
        BLOCK_M = 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _index_select_min_kernel[grid](x, indices, out, M, N, IDX, BLOCK_M=BLOCK_M, BLOCK_N=N, BLOCK_I=IDX)
        return out

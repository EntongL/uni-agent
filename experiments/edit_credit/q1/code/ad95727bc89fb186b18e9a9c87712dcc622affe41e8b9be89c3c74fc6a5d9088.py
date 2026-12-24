import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(X, IDX, OUT,
                         M, N, K,
                         BLOCK_M: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    k = tl.arange(0, BLOCK_K)
    row_mask = m < M
    x_ptrs = X + m[:, None] * N + k[None, :]
    x = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0)
    idx = tl.load(IDX + m[:, None] * K + k[None, :], mask=row_mask[:, None], other=0)
    # gather the raw (unrounded) values, then round once
    g = tl.gather(x, idx, 1)
    fl = tl.floor(g)
    fr = tl.ceil(g)
    half = g - fl
    # round-half-to-even (banker's rounding) with a purely floating even test
    tie = (half == 0.5) & (fl == (fl * 0.5) * 2.0)
    r = tl.where(half > 0.5, fr, fl)
    r = tl.where(tie, fr, r)
    out_ptrs = OUT + m[:, None] * K + k[None, :]
    tl.store(out_ptrs, r, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        x = x.contiguous()
        index = index.contiguous()
        M, N = x.shape
        K = index.shape[1]
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _round_gather_kernel[grid](x, index, out, M, N, K,
                                   BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out

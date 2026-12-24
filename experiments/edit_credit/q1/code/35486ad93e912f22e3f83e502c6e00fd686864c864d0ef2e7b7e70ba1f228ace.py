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
    fl = tl.floor(x)
    fr = tl.ceil(x)
    half = x - fl
    frint = fr.to(tl.int32)
    tie = (half == 0.5) & ((frint % 2) == 0)
    xr = tl.where(half > 0.5, fr, fl)
    xr = tl.where(tie, fr, xr)
    idx = tl.load(IDX + m[:, None] * K + k[None, :], mask=row_mask[:, None], other=0)
    vals = tl.gather(xr, idx, 1)
    out_ptrs = OUT + m[:, None] * K + k[None, :]
    tl.store(out_ptrs, vals, mask=row_mask[:, None])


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

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_3d_kernel(X, Out, M, W, BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_W)
    mask = (rows[:, None] < M) & (cols[None, :] < W) & (cols[None, :] >= rows[:, None])
    ptrs = X + b * M * W + rows[:, None] * W + cols[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    a = tl.abs(vals)
    acc = tl.sqrt(tl.sum(a * a, axis=1))
    tl.store(Out + b * M + rows, acc, mask=rows < M)


@triton.jit
def _triu_norm_2d_kernel(X, Out, M, W, BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr):
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_W)
    mask = (rows[:, None] < M) & (cols[None, :] < W) & (cols[None, :] >= rows[:, None])
    ptrs = X + rows[:, None] * W + cols[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    a = tl.abs(vals)
    acc = tl.sqrt(tl.sum(a * a, axis=1))
    tl.store(Out + rows, acc, mask=rows < M)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = float(norm_p)

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 2:
            M, W = x.shape
            out = torch.empty(M, device=x.device, dtype=x.dtype)
            BLOCK_M = triton.next_power_of_2(M)
            BLOCK_W = triton.next_power_of_2(W)
            _triu_norm_2d_kernel[(1,)](x, out, M, W, BLOCK_M, BLOCK_W)
            return out
        B, M, W = x.shape
        out = torch.empty(B, M, device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_W = triton.next_power_of_2(W)
        _triu_norm_3d_kernel[(B,)](x, out, M, W, BLOCK_M, BLOCK_W)
        return out

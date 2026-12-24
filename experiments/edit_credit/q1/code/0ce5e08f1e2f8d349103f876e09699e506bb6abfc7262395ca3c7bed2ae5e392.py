import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, DIM: tl.constexpr, BLOCK: tl.constexpr):
    if DIM == 0:
        col = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        x = tl.load(X + offs * N + col, mask=mask, other=float('-inf'))
        x = tl.where(mask, x, float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        denom = tl.sum(e, axis=0)
        y = e / denom
        tl.store(Out + offs * N + col, y, mask=mask)
    else:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
        x = tl.where(mask, x, float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        denom = tl.sum(e, axis=0)
        y = e / denom
        tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            out_shape = (1, M, N)
            block = triton.next_power_of_2(M)
            grid = (N,)
        else:
            out_shape = (M, 1, N)
            block = triton.next_power_of_2(N)
            grid = (M,)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _softmax_unsqueeze_kernel[grid](x, out, M, N, DIM=self.dim, BLOCK=block)
        return out

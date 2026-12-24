import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X has shape (M, N). Softmax along `dim`, then unsqueeze at `dim`.
    # dim==0: softmax along axis 0 (M rows), output (1, M, N)
    # dim==1: softmax along axis 1 (N cols), output (M, 1, N)
    if dim == 0:
        # softmax along axis 0: for each column j, normalize over M rows
        col = tl.program_id(0)
        offs = tl.arange(0, BLOCK_M)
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
        # softmax along axis 1: for each row i, normalize over N cols
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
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
            grid = (N,)
            BLOCK_M = max(16, triton.next_power_of_2(M))
            BLOCK_N = 1
        else:
            out_shape = (M, 1, N)
            grid = (M,)
            BLOCK_M = 1
            BLOCK_N = max(16, triton.next_power_of_2(N))
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _softmax_unsqueeze_kernel[grid](x, out, M, N, self.dim,
                                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

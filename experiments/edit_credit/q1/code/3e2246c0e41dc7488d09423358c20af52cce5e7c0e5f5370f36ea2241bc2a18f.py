import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, N,
                          clamp_val,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()
        self.softmax_dim = self.softmax_dim % ndim
        if self.softmax_dim == ndim - 1:
            n_rows = x.numel() // x.shape[-1]
            n_cols = x.shape[-1]
        else:
            n_rows = x.numel() // x.shape[self.softmax_dim]
            n_cols = x.shape[self.softmax_dim]

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (n_rows,)
        _clamp_softmax_kernel[grid](
            x, out, n_cols,
            float(self.clamp_val),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

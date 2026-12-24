import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(X, Out, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = X + row * n_cols

    # Pass 1: SiLU + max + sumexp
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    s = tl.sigmoid(x)
    silu = x * s
    m = tl.max(silu, 0)
    e = tl.exp(silu - m)
    lse = m + tl.log(tl.sum(e, 0))

    # Pass 2: write log_softmax(silu)
    y = silu - lse
    tl.store(Out + row * n_cols + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _silu_log_softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out

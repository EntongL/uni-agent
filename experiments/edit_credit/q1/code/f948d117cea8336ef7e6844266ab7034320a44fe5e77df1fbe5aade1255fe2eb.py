import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_row_kernel(X, Y,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # Softmax normalization (max-subtraction for numerical stability).
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    # softmax(x) = exp(x - m) / denom ;  result = exp(softmax(x))
    s = e / denom

    # exp(s) = exp2(s * ln2), avoiding an explicit pow on a scalar.
    LN2 = 1.4426950408889634
    y = tl.exp2(s * LN2)
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_exp_row_kernel[(B,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y

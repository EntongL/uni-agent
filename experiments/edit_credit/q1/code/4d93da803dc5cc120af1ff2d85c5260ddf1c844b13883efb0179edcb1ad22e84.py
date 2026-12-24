import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("inf"))
    # softmax(-x, dim=1): stable form.
    # softmax(-x)_i = exp(-x_i - max_j(-x_j)) / sum_j exp(-x_j - max_k(-x_k))
    # max_j(-x_j) = -min_j(x_j), so subtracting it = adding min(x).
    # => exp(-(x_i - min(x))) / sum_j exp(-(x_j - min(x)))
    m = tl.min(x, 0)
    e = tl.exp(-(x - m))
    s = tl.sum(e, 0)
    y = e / s
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _neg_softmax_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y

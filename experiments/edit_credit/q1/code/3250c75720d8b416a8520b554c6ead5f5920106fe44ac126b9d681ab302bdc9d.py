import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N + offs
    x = tl.load(X + base, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, 0)
    softmax = e / denom
    result = tl.exp(softmax)
    tl.store(Y + base, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            M, N = 1, x.shape[0]
        else:
            M = x.shape[0]
            N = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_exp_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        if len(shape) == 1:
            return y.reshape(shape)
        return y


def get_inputs():
    x = torch.randn(16, 5)
    return [x]


def get_init_inputs():
    return []

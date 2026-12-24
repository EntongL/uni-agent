import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + row * N + offs_n, mask=mask, other=0.0)
    # SiLU: x * sigmoid(x)
    silu = x * tl.sigmoid(x)
    silu = tl.where(mask, silu, float("-inf"))
    # log_softmax over the N axis
    m = tl.max(silu, axis=0)
    e = tl.exp(silu - m)
    s = tl.sum(e, axis=0)
    s = tl.where(s == 0.0, 1.0, s)
    logsoftmax = silu - m - tl.log(s)
    logsoftmax = tl.where(mask, logsoftmax, 0.0)
    tl.store(out_ptr + row * N + offs_n, logsoftmax, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _run(x):
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK_N = max(16, _next_pow2(N))
    grid = (M,)
    _silu_log_softmax_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _run(x)

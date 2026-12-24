import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logsoftmax_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + row * N + offs
    x = tl.load(xptr)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu = x / (1.0 + tl.exp(-x))
    # log_softmax(silu, dim=1)
    m = tl.max(silu, 0)
    shifted = silu - m
    e = tl.exp(shifted)
    lse = m + tl.log(tl.sum(e, 0))
    out = silu - lse
    optr = Out + row * N + offs
    tl.store(optr, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_logsoftmax_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

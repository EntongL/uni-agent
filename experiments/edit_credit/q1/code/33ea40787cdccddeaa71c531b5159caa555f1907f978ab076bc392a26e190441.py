import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT,
                         M, N,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # pass 1: row max value (first-occurrence semantics via value only)
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    mval = tl.max(vals)

    # pass 2: first index achieving the max
    idxs = tl.where((vals == mval) & mask, offs, BLOCK_SIZE)
    first = tl.min(idxs)

    # keepdim=True -> output shape [M, 1]
    res = first.to(tl.float32) + 1e-10
    tl.store(OUT + row, 1.0 / tl.sqrt(res))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.size(0)
        N = x.size(-1)
        out = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].size()[1]]

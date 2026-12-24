import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, S, K, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    acc = tl.zeros([BLOCK_SIZE], tl.int1)
    base = x_ptr + b * S * K + offs
    for s in range(0, S):
        v = tl.load(base + s * K, mask=mask, other=0.0)
        acc = acc | (tl.erf(v) != 0)
    tl.store(out_ptr + b * K + offs, acc.to(tl.int8), mask=mask)


def _pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            B, S, K = x.shape
        else:
            B, K = x.shape
            S = 1
        out = torch.empty(B, K, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = _pow2(K)
        _erf_any_kernel[(B,)](x, out, S, K, BLOCK_SIZE=BLOCK_SIZE)
        return out

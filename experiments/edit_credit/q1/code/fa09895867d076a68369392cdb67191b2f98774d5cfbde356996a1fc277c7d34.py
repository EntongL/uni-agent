import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    denom_safe = tl.where(denom == 0, 1.0, denom)
    result = exp / denom_safe
    inf = float('inf')
    out = (result == inf) | (result == -inf)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        if ndim == 2:
            M, N = shape[0], shape[1]
            x2 = x.view(M, N)
        else:
            N = shape[-1]
            M = x.numel() // N
            x2 = x.view(M, N)
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_isinf_kernel[(M,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.view(shape)

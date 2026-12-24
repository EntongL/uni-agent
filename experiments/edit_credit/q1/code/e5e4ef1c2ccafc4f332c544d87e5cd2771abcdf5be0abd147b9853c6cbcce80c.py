import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out,
                        N: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    out = tl.exp(p)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        _softmax_exp_kernel[(M,)](x, out, N=N, BLOCK_N=BLOCK_N)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sign_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, 0)
    e = tl.exp(x)
    e = e / tl.sum(e, 0)
    out = tl.where(e > 0, 1.0, tl.where(e < 0, -1.0, 0.0))
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        BLOCK = triton.next_power_of_2(n)
        _softmax_sign_kernel[(rows,)](x, out, n, BLOCK=BLOCK)
        return out

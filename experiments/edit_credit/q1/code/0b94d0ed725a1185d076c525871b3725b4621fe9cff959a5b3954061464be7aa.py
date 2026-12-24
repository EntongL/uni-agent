import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus: log(1 + exp(x))
    s1 = tl.log(1.0 + tl.exp(x))
    s2 = tl.log(1.0 + tl.exp(s1))
    tl.store(Out + offs, s2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n, BLOCK),)
        _double_softplus_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

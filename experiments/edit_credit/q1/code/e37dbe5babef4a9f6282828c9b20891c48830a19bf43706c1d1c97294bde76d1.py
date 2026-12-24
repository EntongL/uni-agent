import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_sign_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x + 1)
    s = tl.where(y > 0, 1.0, tl.where(y < 0, -1.0, 0.0))
    tl.store(Out + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _log1p_sign_kernel[grid](x, out, n, BLOCK=block)
        return out

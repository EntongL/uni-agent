import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask)
    # sign(x) = (x > 0) - (x < 0)
    sgn = (vals > 0).to(vals.dtype) - (vals < 0).to(vals.dtype)
    c = 0.7978845608028654
    gelu = 0.5 * sgn * (1 + tl.tanh(c * (sgn + 0.0490667 * sgn * sgn * sgn)))
    tl.store(OUT + idx, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

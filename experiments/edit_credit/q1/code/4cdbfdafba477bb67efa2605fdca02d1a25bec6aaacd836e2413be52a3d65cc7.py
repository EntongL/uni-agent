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
    pos = (vals > 0).to(vals.dtype)
    neg = (vals < 0).to(vals.dtype)
    sgn = pos - neg
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    c = 0.7978845608028654
    inner = c * (sgn + 0.0490667 * sgn * sgn * sgn)
    e = tl.exp(2.0 * inner)
    tanh_val = (e - 1.0) / (e + 1.0)
    gelu = 0.5 * sgn * (1.0 + tanh_val)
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

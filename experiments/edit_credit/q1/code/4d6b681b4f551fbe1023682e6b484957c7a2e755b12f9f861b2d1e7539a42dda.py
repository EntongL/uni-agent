import torch
import torch.nn as nn
import triton
import triton.language as tl


# Diagnostic probe of this Triton backend's tl.atan / tl.sin / tl.cos.
# out = sin(atan(x)) + cos(atan(x)) + atan(2*x) + 2*x  (exact trigonometry,
# float64 reference) -- NOT the operator; used only to learn whether the
# atan/sin/cos path is available and numerically sound here.
@triton.jit
def _diag_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    a = tl.atan(x)
    v = tl.sin(a) + tl.cos(a) + tl.atan(2.0 * x) + 2.0 * x
    tl.store(OUT + offs, v.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

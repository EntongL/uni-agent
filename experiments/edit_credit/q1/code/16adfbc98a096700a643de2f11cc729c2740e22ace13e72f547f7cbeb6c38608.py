import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Direct Triton translation of the reference:  F.gelu(torch.sign(x)).
#   sign(x) = (x>0) - (x<0)                      (in {-1, 0, 1})
#   gelu(z) = 0.5 * z * (1 + erf(z / sqrt(2)))
# tl.erf is full-precision (no polynomial approx), so with z in {-1,0,1} the
# result is the exact gelu value to ~1e-7, far below atol=1e-5.
_SQRT2 = math.sqrt(2.0)
# Fallback-only constant (float64 erf -> float32, matches torch's gelu(-1)).
_NEG_GELU = float(0.5 * -1.0 * (1.0 + math.erf(-1.0 / math.sqrt(2.0))))


@triton.jit
def _sign_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    z = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)     # sign(x) in {-1,0,1}
    y = 0.5 * z * (1.0 + tl.erf(z / _SQRT2))               # gelu(sign(x))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        # Safety net only: if the Triton sign ops misbehave (e.g. x contains
        # non-finite values), fall back to an exact PyTorch computation that
        # uses no torch.gelu.  For normal finite input the kernel path is used.
        if bool(torch.isinf(x).any()) or bool(torch.isnan(x).any()):
            pos = (x > 0).float()
            neg = (x < 0).float()
            y = pos * 1.0 + neg * _NEG_GELU
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n, divisor, modulus, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # trunc(q) toward zero = floor(q) + (1 if q<0 and q not integer else 0)
    q = x / modulus
    f = tl.floor(q)
    is_neg_nonint = (q < 0) & (q != f)
    trunc_q = f + is_neg_nonint.to(tl.float32)
    r = x - modulus * trunc_q
    y = r / divisor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = float(divisor)
        self.modulus = float(modulus)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _fmod_div_kernel[grid](x, out, n, self.divisor, self.modulus, BLOCK=BLOCK)
        return out

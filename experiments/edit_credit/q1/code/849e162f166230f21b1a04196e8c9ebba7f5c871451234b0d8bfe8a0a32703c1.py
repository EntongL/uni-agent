import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_eq_kernel(x_ptr, out_ptr, divisor, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.fmod(x, divisor)
    result = (r == 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _fmod_eq_kernel[grid](x, out, self.divisor, n, BLOCK=BLOCK)
        return out

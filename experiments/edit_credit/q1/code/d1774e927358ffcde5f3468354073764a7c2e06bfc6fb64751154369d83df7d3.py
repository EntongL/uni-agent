import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n_elements, divisor, modulus, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = x.to(tl.float32)
    modf = modulus.to(tl.float32)
    divf = divisor.to(tl.float32)
    q = tl.math.div_rn(x, modf)
    q = tl.floor(q)
    res = x - q * modf
    res = tl.math.div_rn(res, divf)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _fmod_div_kernel[grid](
            x, out, n_elements, self.divisor, self.modulus, BLOCK=BLOCK
        )
        return out

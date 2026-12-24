import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n_elements, divisor, modulus,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # fmod(x, m) = x - trunc(x / m) * m, with trunc toward zero
    qf = x / modulus
    sign = tl.where(qf < 0, -1.0, 1.0)
    q = sign * tl.math.floor(tl.abs(qf))
    y = x - q * modulus
    z = y / divisor
    tl.store(out_ptr + offs, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _fmod_div_kernel[grid](
            x, out, n_elements, self.divisor, self.modulus,
            BLOCK=BLOCK,
        )
        return out

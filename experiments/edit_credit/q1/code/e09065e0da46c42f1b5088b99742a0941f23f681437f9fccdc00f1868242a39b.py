import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n_elements,
                      divisor, modulus, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        q = x / modulus
        trunc_q = tl.where(q < 0, tl.math.ceil(q), tl.math.floor(q))
        m = x - trunc_q * modulus
        r = m / divisor
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _fmod_div_kernel[grid](
            x, out, n_elements,
            self.divisor, self.modulus,
            BLOCK=BLOCK,
        )
        return out

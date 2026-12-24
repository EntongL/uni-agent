import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_div_kernel(x_ptr, out_ptr, n_elements, divisor, modulus,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    x = tl.load(x_ptr + idx, mask=mask)
    r = x - modulus * tl.math.floor(x / modulus)
    y = r / divisor
    tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, modulus):
        super().__init__()
        self.divisor = divisor
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _fmod_div_kernel[grid](
            x, out, n_elements,
            self.divisor, self.modulus,
            BLOCK=BLOCK,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    s = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)
    # Replicate torch's erf (Abramowitz & Stegun 7.1.26) in fp32, Horner form.
    p = 1.0
    p = p * s + 0.27839701
    p = p * s - 0.23038923
    p = p * s + 0.000125201
    p = p * s - 0.001075204
    p = p * s + 0.005353109
    p = p * s - 0.045625162
    p = p * s + 0.216143789
    p = p * s - 0.747855607
    p = p * s + 1.061405429
    erf = p * s
    # gelu erf mode: 0.5 * s * (1 + erf(s / sqrt(2)))
    r = 0.5 * s * (1.0 + erf)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

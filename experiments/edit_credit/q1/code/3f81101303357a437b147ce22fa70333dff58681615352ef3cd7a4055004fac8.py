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
    # elementwise sign -> s in {-1, 0, 1}
    s = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)
    # gelu erf mode, computed in fp64 for precision: 0.5 * s * (1 + erf(s / sqrt(2)))
    s64 = s.to(tl.float64)
    r = 0.5 * s64 * (1.0 + tl.erf(s64 / 1.4142135623730951))
    tl.store(out_ptr + offsets, r.to(tl.float32), mask=mask)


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

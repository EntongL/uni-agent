import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_erf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    # sign(x) in {-1, 0, 1}; erf(0)=0, erf(+-1)=+-ERF1.
    # Derive sign via comparisons (tl.sign unavailable in this Triton build).
    ERF1c = 0.84270079294971486934  # erf(1) high-precision literal
    pos = (x > 0).to(tl.float32)
    neg = (x < 0).to(tl.float32)
    out = pos * ERF1c - neg * ERF1c
    tl.store(Y + block_off, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_erf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y

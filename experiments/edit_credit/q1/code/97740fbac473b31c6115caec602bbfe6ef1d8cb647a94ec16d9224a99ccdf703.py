import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mask_kernel(X, OUT, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    sig = 1.0 / (1.0 + tl.exp(-x))
    silu = x * sig
    eq = tl.where(x == threshold, 1.0, 0.0)
    out = silu * eq
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_mask_kernel[grid](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hs_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    # tanh(tanh(x))
    t1 = tl.math.tanh(x)
    t2 = tl.math.tanh(t1)
    # hardsigmoid default alpha=1, beta=3: clamp(x/6 + 0.5, 0, 1)
    hs = t2 / 6.0 + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
    tl.store(OUT + block_off, hs, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_hs_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

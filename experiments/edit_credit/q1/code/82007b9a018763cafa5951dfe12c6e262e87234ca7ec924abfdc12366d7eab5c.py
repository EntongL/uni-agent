import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # relu then sign: result is 1 where x > 0, else 0
    r = tl.where(x > 0, 1.0, 0.0)
    tl.store(OUT + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # grid sized to cover all elements; small tensors fine
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_sign_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

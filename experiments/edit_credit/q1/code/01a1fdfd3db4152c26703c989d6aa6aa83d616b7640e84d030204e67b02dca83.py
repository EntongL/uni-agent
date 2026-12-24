import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_mul_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # min(sp, 1.0)
    sp = tl.minimum(sp, 1.0)
    # * 0.5
    sp = sp * 0.5
    # min(sp, 1.0)  (no-op since max is 0.5)
    sp = tl.minimum(sp, 1.0)
    # * 2.0
    sp = sp * 2.0
    tl.store(OUT + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_min_mul_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

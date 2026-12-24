import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lt_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # relu then lt 0.5: result True where 0 <= x < 0.5
    r = tl.maximum(x, 0.0)
    res = (r < 0.5)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_elements = x.numel()
        out = torch.empty(shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_lt_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

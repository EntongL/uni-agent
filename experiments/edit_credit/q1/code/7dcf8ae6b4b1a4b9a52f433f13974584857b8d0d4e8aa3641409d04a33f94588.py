import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_scale_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # weight is a 0-dim scalar tensor -> load a single value, broadcast to block
    w = tl.load(W)
    xr = tl.maximum(x, 0.0)
    res = xr * w
    tl.store(OUT + offsets, res, mask=mask)


def _num_programs_needed(n_elements, BLOCK_SIZE):
    return (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (_num_programs_needed(n_elements, BLOCK_SIZE),)
        _relu_scale_kernel[grid](x, weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

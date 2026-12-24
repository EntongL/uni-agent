import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_ceil_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    isneg = (x == float("-inf")).to(tl.float32)
    res = tl.ceil(isneg)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        num_programs = triton.cdiv(n_elements, BLOCK_SIZE)
        _isneginf_ceil_kernel[(num_programs,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

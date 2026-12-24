import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # stable softplus(x) = max(x, 0) + log(1 + exp(-|x|)) == log(1 + exp(x))
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    fl = tl.floor(sp)
    tl.store(OUT + offsets, fl, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_floor_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

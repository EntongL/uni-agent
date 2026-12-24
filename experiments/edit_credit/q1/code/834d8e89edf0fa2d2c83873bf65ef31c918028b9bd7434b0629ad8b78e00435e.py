import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_softplus_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # Softplus with beta=1, threshold=20: where(x > 20, x, log(1 + exp(x)))
    # Use stable log1p(exp(x))
    ex = tl.exp(x)
    sp = tl.log1p(ex)
    # threshold: where x > 20, use x directly
    sp = tl.where(x > 20.0, x, sp)
    result = tl.sin(sp)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _sin_softplus_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log10_minimum_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    result = tl.minimum(tl.log10(x), y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _log10_minimum_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out

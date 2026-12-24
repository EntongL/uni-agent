import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    is_inf = tl.isinf(x)
    y = tl.where(is_inf, 1.0, 0.0) / 2.0
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_div_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

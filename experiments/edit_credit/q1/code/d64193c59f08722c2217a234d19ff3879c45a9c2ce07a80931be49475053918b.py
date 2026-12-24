import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_neg_kernel(inp, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(inp + offs, mask=mask)
    result = -tl.ceil(vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _ceil_neg_kernel[grid](x, out, n_elements)
        return out

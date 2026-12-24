import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_leakyrelu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # abs then LeakyReLU (negative_slope=0.01): abs makes all values >= 0,
    # so LeakyReLU returns the value unchanged for x >= 0.
    result = tl.abs(x)
    result = tl.where(result >= 0, result, 0.01 * result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_leakyrelu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

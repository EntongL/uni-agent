import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_nan_to_num_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2inv = 0.7071067811865476
    x_gelu = 0.5 * x * (1.0 + tl.math.erf(x * sqrt2inv))
    # nan_to_num defaults: nan->0, posinf->max_float, neginf->min_float
    finfo_max = torch.finfo(x.dtype).max
    out_val = tl.where(tl.isinf(x_gelu), tl.where(x_gelu > 0, finfo_max, -finfo_max), x_gelu)
    out_val = tl.where(tl.isnan(out_val), 0.0, out_val)
    tl.store(OUT + block_offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_nan_to_num_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

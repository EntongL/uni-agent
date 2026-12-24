import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_nan_to_num_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log(x + 1.0)
    # NaN detection: y != y
    is_nan = y != y
    # +inf detection: y > 0 and y * 0 != 0  (inf*0 = nan)
    is_posinf = (y > 0) & (y * 0.0 != 0.0)
    # -inf detection: y < 0 and y * 0 != 0
    is_neginf = (y < 0) & (y * 0.0 != 0.0)
    y = tl.where(is_nan, 0.0, y)
    y = tl.where(is_posinf, 1.7976931348623157e308, y)
    y = tl.where(is_neginf, -1.7976931348623157e308, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _log1p_nan_to_num_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

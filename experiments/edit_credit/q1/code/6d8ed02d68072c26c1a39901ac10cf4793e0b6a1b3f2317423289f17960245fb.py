import torch
import triton
import triton.language as tl


@triton.jit
def _bankers_round(y):
    # Round to nearest even (matches torch.round).
    f = tl.floor(y)
    frac = y - f
    d_lower = frac
    d_upper = 1.0 - frac
    lower_even = (f - 2.0 * tl.floor(0.5 * f)) < 0.5
    take_upper = (d_upper < d_lower) | ((d_upper == d_lower) & (~lower_even))
    return f + take_upper.to(tl.float32)


@triton.jit
def _log1p_round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.math.log(1.0 + x)
    y = _bankers_round(y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

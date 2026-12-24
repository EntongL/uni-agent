import torch
import triton
import triton.language as tl


@triton.jit
def _round_half_to_even(y):
    f = tl.floor(y)
    frac = y - f
    # round to nearest, ties to even
    r = tl.floor(y + 0.5)
    # fix the exact .5 case to round to even
    tie = (frac == 0.5)
    even_floor = (f % 2 == 0)
    r = tl.where(tie & even_floor, f, r)
    return r


@triton.jit
def _log1p_round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.log(x + 1.0)
    y = _round_half_to_even(y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

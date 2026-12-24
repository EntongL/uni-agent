import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # torch.round uses banker's rounding (round half to even).
    flr = tl.floor(x)
    frac = x - flr
    # round half away from zero gives nearest for non-.5 ties
    nearest = tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
    # when exactly a half, pick the even neighbor
    is_half = frac == 0.5
    up = flr + 1.0
    dn = flr - 1.0
    ev = tl.where((flr % 2) == 0, flr, up)
    ev_dn = tl.where((dn % 2) == 0, dn, flr)
    r = tl.where(is_half, tl.where(x >= 0, ev, ev_dn), nearest)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

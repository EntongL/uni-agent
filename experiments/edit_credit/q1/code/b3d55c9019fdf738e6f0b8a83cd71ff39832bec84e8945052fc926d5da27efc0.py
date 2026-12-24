import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_ceil_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # result = ceil(round(x)); round(x) is an integer so ceil is identity.
    # torch.round uses round-half-to-even (banker's rounding).
    fl = tl.floor(x)
    frac = x - fl
    # round half to even: if frac > 0.5 round up, < 0.5 round down,
    # == 0.5 round to even integer.
    rounded = tl.where(
        frac > 0.5,
        fl + 1.0,
        tl.where(
            frac < 0.5,
            fl,
            tl.where((fl.to(tl.int32) & 1) == 0, fl, fl + 1.0),
        ),
    )
    result = tl.ceil(rounded)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _round_ceil_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

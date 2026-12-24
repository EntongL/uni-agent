import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # round half to even (banker's rounding), matching torch.round
    fl = tl.floor(x)
    frac = x - fl
    # when frac == 0.5, round so the result is even:
    # result is fl+1; it is even when fl is odd
    rounded = tl.where(
        (frac > 0.5) | ((frac == 0.5) & (fl % 2 == 1)),
        fl + 1,
        fl,
    )
    # fmod(rounded, 2)
    y = rounded - 2.0 * tl.floor(rounded / 2.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _round_fmod_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # torch.round = round-half-to-even (banker's rounding)
    fl = tl.floor(x)
    frac = x - fl
    xr = tl.where(frac > 0.5, fl + 1.0,
                  tl.where(frac < 0.5, fl,
                           tl.where(fl % 2 == 0, fl, fl + 1.0)))
    # Softplus with default beta=1, threshold=20:
    #   x > threshold -> x
    #   x < -threshold -> 0
    #   else -> log(1 + exp(x))
    y = tl.where(xr > 20.0, xr,
                 tl.where(xr < -20.0, 0.0,
                          tl.log(1.0 + tl.exp(xr))))
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

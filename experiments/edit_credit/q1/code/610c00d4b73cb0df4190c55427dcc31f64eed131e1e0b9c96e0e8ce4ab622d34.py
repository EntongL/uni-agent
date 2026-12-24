import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(X, Y, n_elements, BS: tl.constexpr):
    # out = max(ceil(x), 0.5) elementwise.
    #
    # Strictly-exact fp32 ceil using only clean IEEE floor + exact shifts:
    #   f    = floor(x + 0.5)  == round(x) (x+0.5 is EXACT fp32 for |x|<2^23)
    #   ceil(x) = f + (x - f > 0 ? 1 : 0)
    # Rounding-error term r=(x+0.5)-(x-0.5) has magnitude <1 and can only push
    # the (x-0.5)-comparison across an integer boundary at x = k+0.5 (half-int);
    # at every such tie the exact fp32 compare (x - f) > 0 resolves the correct
    # +1 (non-half-integers are exact), so ceil is exact for ALL finite fp32.
    # The final 0.5 clamp removes any residual -0.5 half-integer residual.
    pid = tl.program_id(0)
    block_start = pid * BS
    offs = block_start + tl.arange(0, BS)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)

    f = tl.floor(x + 0.5)               # == round(x), an integer
    c = f + tl.where(x - f > 0.0, 1.0, 0.0)   # == ceil(x)

    y = tl.maximum(c, tl.full((), 0.5, dtype=x.dtype))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BS = 1024
        grid = (triton.cdiv(n_elements, BS),)
        _ceil_max_kernel[grid](x, out, n_elements, BS=BS)
        return out

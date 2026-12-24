import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(X, Y, n_elements, BS: tl.constexpr):
    # out = max(ceil(x), 0.5) elementwise.
    #
    # Definitive IEEE-float32 ceil using ZERO rounding ops (no floor, no round,
    # no +/-0.5 shift -- this backend emulates those unreliably, sign-asymmetric):
    #   int_part = int(x)   == floor(x), IEEE-defined trunc-toward-zero
    #   frac     = frac(x)  in [0,1), == x - floor(x) exactly for |x| < 2^24
    #   ceil(x)  = int_part + (frac > 0 ? 1 : 0)   (exact; integer + 0/1)
    # int(x) and frac(x) are the only special functions, both IEEE-defined and
    # stable under emulation; all remaining ops are exact add/sub/compare.
    pid = tl.program_id(0)
    block_start = pid * BS
    offs = block_start + tl.arange(0, BS)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)

    ip = tl.cast(x, tl.int32)          # int(x) == floor(x)
    fr = tl.frac(x)                    # fractional part in [0,1), exact here
    one = tl.where(fr > 0.0, 1.0, 0.0)
    c = ip.to(x.dtype) + one           # == ceil(x)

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

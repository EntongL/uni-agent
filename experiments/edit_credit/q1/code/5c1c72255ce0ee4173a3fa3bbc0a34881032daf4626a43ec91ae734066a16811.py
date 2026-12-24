import torch
import triton
import triton.language as tl


@triton.jit
def _round_sinc_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X + offs, mask=m)

    # torch.round == round half to even (banker's rounding) for finite values
    fl = tl.floor(x)
    fr = x - fl
    up = fl + 1.0
    dlo = fr          # distance to fl
    dhi = 1.0 - fr    # distance to fl+1
    res = tl.where(dlo < dhi, fl, up)
    tie = (dlo == dhi)
    flip = tl.cast(fl, tl.int64)
    fl_even = ((flip % 2) == 0)
    res = tl.where(tie & fl_even, fl, res)
    res = tl.where(tie & (~fl_even), up, res)
    xr = res

    # torch.sinc(x) = sin(pi*x)/(pi*x), sinc(0) = 1
    pi_xr = 3.141592653589793 * xr
    num = tl.sin(pi_xr)
    is_zero = (pi_xr == 0)
    safe_den = tl.where(is_zero, 1.0, pi_xr)
    sinc_val = num / safe_den
    sinc_val = tl.where(is_zero, 1.0, sinc_val)
    tl.store(OUT + offs, sinc_val, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_sinc_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

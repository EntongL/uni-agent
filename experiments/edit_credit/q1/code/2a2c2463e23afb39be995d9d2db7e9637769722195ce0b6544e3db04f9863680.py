import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    v = tl.log(x + 1.0)

    f = tl.math.floor(v)
    frac = v - f
    frac_abs = tl.math.abs(frac)
    # torch.round is banker's rounding: round half to even.
    rounded = tl.where(
        frac_abs > 0.5,
        f + 1.0,
        tl.where(frac_abs < 0.5, f, tl.where((f % 2.0) == 0.0, f, f + 1.0)),
    )
    tl.store(y_ptr + offsets, rounded, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y

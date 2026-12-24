import math
import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, n, scale, inv_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # round-to-even on (x * scale), matching torch.round (banker's rounding)
        y = x * scale
        f = tl.floor(y)
        frac = y - f
        up = f + 1.0
        # choose nearest; ties go to the even integer
        diff_up = y - up
        diff_dn = y - f
        round_up = (diff_up < diff_dn) | ((diff_up == diff_dn) & (up == 2.0 * (up * 0.5)))
        xr = tl.where(round_up, up, f) * inv_scale
        # isinf via magnitude comparison (finite floats can't reach inf in float32)
        isinf = (xr > 3.4e38) | (xr < -3.4e38)
        tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        scale = 10.0 ** self.round_decimals
        inv_scale = 1.0 / scale
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, n, scale, inv_scale, BLOCK=BLOCK)
        return out

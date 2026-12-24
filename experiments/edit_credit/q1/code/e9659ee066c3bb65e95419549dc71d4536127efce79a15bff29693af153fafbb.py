import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tan_k(x, c):
    # tan(x) via sincos. Fallback to tan identity tan(x) = -tan(x - pi/2)
    # for elements near a pole where |cos| ~ 0, matching torch's inf sign.
    s, c_ = tl.sin(x), tl.cos(x)
    halfpi = 1.5707963267948966192313216916397514420985846996876
    c_abs = tl.abs(c_)
    pole = c_abs < c
    s_p = tl.sin(x - halfpi)
    c_p = tl.cos(x - halfpi)
    t_main = s / c_
    t_pole = -s_p / c_p
    return tl.where(pole, t_pole, t_main)


@triton.jit
def _repeat_interleave_tan_kernel(
    x_ptr, out_ptr,
    n, r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    in_mask = offs < n
    # out index -> in index : in = offs // r
    in_idx = offs // r
    xv = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
    yv = _tan_k(xv, 1e-30)
    tl.store(out_ptr + offs, yv, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        ndim = x.dim()
        if ndim == 0:
            out = torch.empty((r,), dtype=x.dtype, device=x.device)
            x0 = x.reshape(1)
            BLOCK_SIZE = max(16, triton.next_power_of_2(r))
            _repeat_interleave_tan_kernel[(1,)](
                x0, out, r, r, BLOCK_SIZE=BLOCK_SIZE)
            return out.reshape(())
        x_1d = x.reshape(-1)
        n = x_1d.shape[0]
        m = n * r
        out = torch.empty((m,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(m, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](
            x_1d, out, n, r, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape + (r,))

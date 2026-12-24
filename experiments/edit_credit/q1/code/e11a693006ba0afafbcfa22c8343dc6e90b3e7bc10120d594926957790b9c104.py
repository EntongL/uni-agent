import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, N,
                      d_int, f_int,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xi = xf.to(tl.int64)
    qi = (xi // d_int).to(tl.int64)
    r = xf - (qi * f_int).to(xf.dtype)
    y = tl.rsqrt(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](
            x.reshape(-1), out.reshape(-1), N,
            int(self.dividend), float(self.dividend),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

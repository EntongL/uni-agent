import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(Xp, Op, D, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    xf = x.to(tl.float32)
    # torch.remainder(x, D) for int dividend: x - floor(x / D) * D  (int64)
    r = xf - tl.floor(xf / D) * D
    # torch.rsqrt(int64) -> float32(r); rsqrt(0)=+inf handled by IEEE division
    out = tl.rsqrt(r)
    tl.store(Op + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, float(self.dividend), N, BLOCK_SIZE=BLOCK_SIZE)
        return out

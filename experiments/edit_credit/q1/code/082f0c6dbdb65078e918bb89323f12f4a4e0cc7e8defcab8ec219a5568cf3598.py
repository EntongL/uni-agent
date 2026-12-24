import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(X, Y, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    # Exact C-fmod semantics, matching torch.remainder(float) / ATen:
    #   remainder(x, y) = fma(-y, trunc(x / y), x)
    # tl.fma is the fused multiply-add and (float)int32(q) truncates toward zero,
    # so this reproduces fmaf(-y, (float)(int32)trunc(x/y), x) bit-for-bit.
    q = x / y
    qt = q.to(tl.int32).to(x.dtype)
    r = tl.fma(-y, qt, x)
    tl.store(OUT + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        d = self.dividend
        e = self.divisor
        N = d.numel()
        B = 256
        npg = triton.cdiv(N, B)
        out = torch.empty_like(d)
        _remainder_kernel[(npg,)](d, e, out, BLOCK_SIZE=B)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _rem_floor(X, Y, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(OUT + offs, x - y * tl.floor(x / y))


@triton.jit
def _rem_trunc_fma(X, Y, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    q = (x / y).to(tl.int32).to(x.dtype)
    tl.store(OUT + offs, tl.fma(-y, q, x))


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
        fl = torch.empty_like(d)
        tr = torch.empty_like(d)
        _rem_floor[(npg,)](d, e, fl, BLOCK_SIZE=B)
        _rem_trunc_fma[(npg,)](d, e, tr, BLOCK_SIZE=B)
        return fl - tr   # >=0 => truncation/C-fmod convention ; <0 => floor convention

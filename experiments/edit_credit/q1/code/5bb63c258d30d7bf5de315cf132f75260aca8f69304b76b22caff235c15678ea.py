import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_kernel(X, Y, Out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    # C-fmod: quotient truncated toward zero, remainder sign follows x
    q = (x / y).to(tl.int32)
    r = x - y * q.to(x.dtype)
    tl.store(Out + offs, r)


@triton.jit
def _equal_kernel(X, R, FLAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    r = tl.load(R + offs)
    eq = (x == r).to(tl.int32)
    all_eq = tl.min(eq, 0)
    tl.store(FLAG + pid, all_eq)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        div = self.dividend
        dvr = self.divisor
        res = self.result
        N = div.numel()
        BLOCK_SIZE = 256
        nprog = triton.cdiv(N, BLOCK_SIZE)
        x_out = torch.empty_like(div)
        _fmod_kernel[(nprog,)](div, dvr, x_out, BLOCK_SIZE=BLOCK_SIZE)
        eq_flat = torch.empty(nprog, dtype=torch.int32, device=res.device)
        _equal_kernel[(nprog,)](x_out, res, eq_flat, BLOCK_SIZE=BLOCK_SIZE)
        equal_result = bool(eq_flat.to(torch.bool).all().item())
        return x_out, equal_result

import torch
import triton
import triton.language as tl

# fmodf == C library fmod == torch CUDA remainder bit-for-bit.
try:
    from triton.language.extra import libdevice as _ld
except Exception:
    from triton.language import libdevice as _ld
try:
    _fmodf = _ld.fmodf
except Exception:
    _fmodf = _ld.fmod


@triton.jit
def _fmod_kernel(X, Y, Out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    r = _fmodf(x, y)
    tl.store(Out + offs, r)


@triton.jit
def _eq_kernel(X, R, FLAG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xb = tl.load(X + offs).to(tl.uint32, bitcast=True)
    rb = tl.load(R + offs).to(tl.uint32, bitcast=True)
    eq = (xb == rb).to(tl.int32)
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
        N = div.numel()
        BLOCK_SIZE = 256
        nprog = triton.cdiv(N, BLOCK_SIZE)
        x_out = torch.empty_like(div)
        _fmod_kernel[(nprog,)](div, dvr, x_out, BLOCK_SIZE=BLOCK_SIZE)
        eq_flat = torch.empty(nprog, dtype=torch.int32, device=div.device)
        _eq_kernel[(nprog,)](x_out, self.result, eq_flat, BLOCK_SIZE=BLOCK_SIZE)
        return x_out

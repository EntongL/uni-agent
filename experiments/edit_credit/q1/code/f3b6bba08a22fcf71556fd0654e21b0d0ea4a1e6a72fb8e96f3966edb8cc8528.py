import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fp32(x):
    # tanh(x) = sign(x) * (1 - 2*exp(-2*|x|))
    ax = tl.abs(x)
    sgn = tl.where(x >= 0, 1.0, -1.0)
    return sgn * (1.0 - 2.0 * tl.exp(-2.0 * ax))


@triton.jit
def _tanh_softmax_kernel(X, OUT, N, BC: tl.constexpr, BP: tl.constexpr):
    # Row-major 2-D input of shape (R, N).  Each program owns one contiguous
    # BP*BC column-block of a single row and runs three passes:
    #   1) global row max of tanh, 2) global row sum of exp(tanh - max),
    #   3) normalized write.  All arithmetic in fp32.
    row = tl.program_id(0)
    pc = tl.program_id(1)
    c0 = pc * BP
    offs = tl.arange(0, BC)
    mrow = tl.full((BP,), float("-inf"), tl.float32)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        mrow = tl.maximum(mrow, tl.max(_tanh_fp32(x), 0))
    m = tl.max(mrow, 0)
    srow = tl.zeros((BP,), tl.float32)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        srow += tl.sum(tl.exp(_tanh_fp32(x) - m), 0)
    s = tl.sum(srow, 0)
    for b in range(BP):
        base = row * N + c0 + b * BC
        mask = offs < N - c0 - b * BC
        x = tl.load(X + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        o = tl.exp(_tanh_fp32(x) - m) / s
        o = tl.where(mask, o, 0.0)
        tl.store(OUT + base + offs, o.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        R = shape[0]
        N = x.numel() // R
        out = torch.empty_like(x)
        BC = 1024
        NP = triton.cdiv(N, BC)
        BP = 16
        NCH = triton.cdiv(NP, BP)
        _tanh_softmax_kernel[(R, NCH)](x, out, N, BC=BC, BP=BP)
        return out.view_as(x)

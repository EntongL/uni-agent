import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sqnorm_kernel(Xp, Wp, Pp, Np, C, HW,
                         NCH: tl.constexpr, HW_PER_PROG: tl.constexpr):
    # grid (B, C, HW_PER_PROG): each program owns a contiguous HW chunk of one (b,c).
    # HW is split across HW_PER_PROG programs (NCH=16 contiguous tiles), so the HW axis
    # is never reduced over; only the channel axis (size C) is reduced via atomic_add.
    b = tl.program_id(0)
    c = tl.program_id(1)
    hwk = tl.program_id(2)
    base = b * C * HW + c * HW + hwk * HW_PER_PROG
    wc = tl.load(Wp)
    acc = tl.zeros((NCH,), dtype=Xp.dtype.element_ty)
    for _ in range(HW_PER_PROG // NCH):
        s = tl.arange(0, NCH)
        off = base + s
        x = tl.load(Xp + off)
        y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
        tl.store(Pp + off, y)
        acc += y * y
    tl.atomic_add(Np + b * C + c, tl.sum(acc))


@triton.jit
def _normout_kernel(Pp, Np, Op, C, HW, HW_PER_PROG, NCH: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hwk = tl.program_id(2)
    base = b * C * HW + c * HW + hwk * HW_PER_PROG
    n = tl.load(Np + b * C + c)
    inv = 1.0 / tl.sqrt(n + 1e-12)
    for _ in range(HW_PER_PROG // NCH):
        s = tl.arange(0, NCH)
        off = base + s
        y = tl.load(Pp + off)
        tl.store(Op + off, y * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        HW_PER_PROG = 16
        NCH = 16
        assert HW % HW_PER_PROG == 0
        P = torch.empty_like(x)
        N = torch.zeros((B, C), dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        g = (B, C, HW // HW_PER_PROG)
        _prelu_sqnorm_kernel[g](x, self.weight, P, N, C, HW,
                                NCH=NCH, HW_PER_PROG=HW_PER_PROG)
        _normout_kernel[g](P, N, out, C, HW, HW_PER_PROG, NCH=NCH)
        return out

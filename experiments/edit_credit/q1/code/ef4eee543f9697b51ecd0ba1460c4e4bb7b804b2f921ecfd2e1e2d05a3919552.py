import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, MS, OUT, HW,
                   C: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr):
    # MS[b, c, hw] = X[b, c, hw] * max_{c'} X[b, c', hw];  OUT = MS * sf.
    # CANN Triton rejects cross-length rank-1 broadcast in ANY address, so every
    # load/store address is a single rank-1 vector + scalars:
    #   channel load : hw + arange(BC)*HW          (length BC, no b)
    #   MS/OUT store : b*(C*HW) + row + cc*HW + arange(BLOCK)  (length BLOCK, no hw)
    # b,row derived from pid via the proven lin//HW / lin-b*HW scalar pattern.
    pid = tl.program_id(0)
    lin = pid * BLOCK + tl.arange(0, BLOCK)
    b = lin // HW
    row = lin - b * HW
    base = b * (C * HW)
    hw = row % HW
    for cc in tl.range(0, C):
        xm = tl.load(X + hw + tl.arange(0, BC) * HW)
        rmax = tl.max(xm, 0)
        offs = base + row + cc * HW + tl.arange(0, BLOCK)
        tl.store(MS + offs, xm, mask=offs < C * HW)
        tl.store(OUT + offs, xm * rmax, mask=offs < C * HW)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape[0], x.shape[self.dims], x.shape[self.dims + 1], x.shape[self.dims + 2]
        HW = H * W
        MS = torch.empty((B, C, HW), device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        _maxmul_kernel[(triton.cdiv(B * HW, 1024),)](
            x, MS, out, HW, C=C, BC=triton.next_power_of_2(C), BLOCK=1024)
        return out * float(self.scaling_factor)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_last_kernel(xp, op, M, N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * N + tl.arange(0, N)
    mask = tl.arange(0, N) < N
    base = xp + row * N
    vals = tl.zeros((N,), dtype=tl.float32)
    for i in tl.range(0, M, 8):
        b0 = tl.load(base + i * N + offs, mask=mask, other=0.0).to(tl.float32)
        b1 = tl.load(base + (i + 1) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(base + (i + 2) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b3 = tl.load(base + (i + 3) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b4 = tl.load(base + (i + 4) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b5 = tl.load(base + (i + 5) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b6 = tl.load(base + (i + 6) * N + offs, mask=mask, other=0.0).to(tl.float32)
        b7 = tl.load(base + (i + 7) * N + offs, mask=mask, other=0.0).to(tl.float32)
        vals += tl.where(tl.isinf(b0), 0.0, b0)
        vals += tl.where(tl.isinf(b1), 0.0, b1)
        vals += tl.where(tl.isinf(b2), 0.0, b2)
        vals += tl.where(tl.isinf(b3), 0.0, b3)
        vals += tl.where(tl.isinf(b4), 0.0, b4)
        vals += tl.where(tl.isinf(b5), 0.0, b5)
        vals += tl.where(tl.isinf(b6), 0.0, b6)
        vals += tl.where(tl.isinf(b7), 0.0, b7)
    s = tl.sum(vals, 0)
    tl.store(op + row, s.to(op.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        xp = x.contiguous()
        axis_eff = self.axis % xp.dim()
        nd = xp.dim()
        if axis_eff == nd - 1:
            M = xp.shape[axis_eff]
            R = xp.numel() // M
            out = torch.empty((R,), device=xp.device, dtype=xp.dtype)
            if R == 0 or M == 0:
                return out
            N = triton.next_power_of_2(M)
            if N < 32:
                N = 32
            elif N > 4096:
                N = 4096
            _nansum_last_kernel[(R, M)](xp, out, M, N=N)
            return out
        return torch.nansum(torch.sort(xp, dim=axis_eff).values, dim=axis_eff)

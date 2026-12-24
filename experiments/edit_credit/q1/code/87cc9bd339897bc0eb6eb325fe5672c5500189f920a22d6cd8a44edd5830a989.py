import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    X, O,
    N, S, H,
    Hout,
    PL, PR,
    PV,
    BLOCK: tl.constexpr,
):
    # X : (N, S, H)
    # O : (N, 2, S, Hout)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for base in range(pid, N * S * Hout, npg):
        h = base % Hout
        s = (base // Hout) % S
        n = base // (Hout * S)

        xh = h - PL
        valid = (xh >= 0) & (xh < H)

        xoff = n * S * H + s * H + xh
        offs = xh + tl.arange(0, BLOCK)
        xptr = X + xoff + tl.arange(0, BLOCK)
        xv = tl.load(xptr, mask=valid & (offs >= 0) & (offs < H), other=0.0)
        val = tl.where(valid, xv, PV)

        for c in tl.static_range(2):
            optr = O + ((n * 2 + c) * S + s) * Hout + tl.arange(0, BLOCK)
            tl.store(optr, val, mask=(offs < Hout))


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        N, S, H = x.shape
        Hout = H + self.pad_left + self.pad_right
        out = torch.empty((N, 2, S, Hout), device=x.device, dtype=x.dtype)

        BLOCK = 128
        while BLOCK < Hout:
            BLOCK *= 2
        BLOCK = min(BLOCK, 1024)

        grid = (256,)
        _pad_stack_kernel[grid](
            x, out,
            N, S, H,
            Hout,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out

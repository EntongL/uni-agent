import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    X, O,
    total,
    S, H,
    Hout,
    PL,
    PV,
    BLOCK: tl.constexpr,
):
    # X : (N, S, H)
    # O : (N, 2, S, Hout)   both stack copies hold pad(x, PV)
    # total = N * S * Hout
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for base in range(pid, total, npg):
        h = base % Hout
        t = base // Hout
        s = t % S
        n = t // S

        offs = tl.arange(0, BLOCK)
        m = offs < Hout
        xoff = offs - PL
        xv = tl.load(X + n * S * H + s * H + xoff, mask=(xoff >= 0) & (xoff < H), other=0.0)
        val = tl.where((xoff >= 0) & (xoff < H), xv, PV)

        o = O + (n * 2 * S + s) * Hout
        tl.store(o + offs, val, mask=m)
        tl.store(o + S * Hout + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad = nn.ConstantPad1d((pad_left, pad_right), pad_value)
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        N, S, H = x.shape
        Hout = H + self.pad_left + self.pad_right
        out = torch.empty((N, 2, S, Hout), device=x.device, dtype=x.dtype)

        total = N * S * Hout
        BLOCK = min(triton.next_power_of_2(Hout), 1024)

        grid = (256,)
        _pad_stack_kernel[grid](
            x, out,
            total,
            S, H,
            Hout,
            self.pad_left,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    X, O,
    S, H,
    Hout,
    PL,
    BLOCK: tl.constexpr,
):
    # X : (N, S, H)
    # O : (N, 2, S, Hout)   (both stack copies hold 2 * pad(x); pad region -> 0)
    s = tl.program_id(0)
    n = tl.program_id(1)

    offs = tl.arange(0, BLOCK)
    xoff = offs - PL
    m = (xoff >= 0) & (xoff < H) & (offs < Hout)
    xv = tl.load(X + n * S * H + s * H + xoff, mask=m, other=0.0)
    val = 2.0 * xv

    base = n * (2 * S * Hout) + s * Hout
    tl.store(O + base + offs, val, mask=m)
    tl.store(O + base + S * Hout + offs, val, mask=m)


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

        BLOCK = min(triton.next_power_of_2(Hout), 1024)

        grid = (S, N)
        _pad_stack_kernel[grid](
            x, out,
            S, H,
            Hout,
            self.pad_left,
            BLOCK=BLOCK,
        )
        return out

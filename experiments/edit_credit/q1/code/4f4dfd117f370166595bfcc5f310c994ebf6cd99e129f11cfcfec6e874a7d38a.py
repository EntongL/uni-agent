import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr,        # (B, C, L)
    out_ptr,      # (B, C, Lout)
    B, C, L, Lout,
    KS, STR, PAD, DIL,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    n = KS * B * C * Lout
    inb = offs < n

    k = offs % KS
    t = offs // KS
    l = t % Lout
    bc = t // Lout
    c = bc % C
    b = bc // C

    # scalar per-element math; masked lanes keep idx = -1 (masked out) -> -inf
    base = (STR * l) - PAD + (DIL * k)
    ok = inb & (base >= 0) & (base < L)
    idx = tl.where(ok, b * C * L + c * L + base, -1)

    xvals = tl.load(x_ptr + idx, mask=ok, other=0.0)
    vals = tl.where(ok, tl.sqrt(xvals), float("-inf"))

    vals = tl.reshape(vals, (KS, BLK // KS))
    pooled = tl.max(vals, axis=0)

    oidx = (bc * Lout + l) * KS + k   # all k equal -> same flat index
    tl.store(out_ptr + oidx, pooled, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        STR = self.stride
        PAD = self.padding
        DIL = self.dilation
        Lout = (L + 2 * PAD - DIL * (KS - 1) - 1) // STR + 1

        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)

        BLK = 256
        total = KS * B * C * Lout
        grid = (triton.cdiv(total, BLK),)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, Lout, KS, STR, PAD, DIL,
            BLK=BLK,
        )
        return out

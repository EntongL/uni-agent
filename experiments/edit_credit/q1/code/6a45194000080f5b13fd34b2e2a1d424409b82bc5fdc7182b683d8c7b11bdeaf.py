import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(
    X, OUT,
    S, H, SOUT,
    PL, PR,
    PV,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < S * H

    b = offs // H
    h = offs % H
    s = b // S
    si = b % S

    padded_s = si + PL
    in_range = (padded_s >= 0) & (padded_s < SOUT)

    # X is contiguous [B, S, H]; read it as a flat 1D buffer via offs.
    load_mask = mask & in_range
    val = tl.where(in_range, tl.load(X + offs, mask=load_mask), PV)

    out_off = ((s * SOUT + padded_s) * H + h)
    o1 = 2 * (SOUT * H) + out_off
    tl.store(OUT + out_off, val, mask=mask)
    tl.store(OUT + o1, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        SOUT = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, SOUT, H), dtype=x.dtype, device=x.device)
        total = S * H
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _pad1d_stack_kernel[grid](
            x, out,
            S, H, SOUT,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_kernel(X, OUT,
                         s1: tl.constexpr, s2: tl.constexpr,
                         C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                         B: tl.constexpr,
                         RPP: tl.constexpr):
    pid = tl.program_id(0)
    base_row = pid * RPP
    HW: tl.constexpr = H * W
    CHW: tl.constexpr = C * H * W

    for i in tl.range(RPP):
        row_idx = base_row + i
        # Decompose: row_idx = b * (C*H) + c * H + h
        h = row_idx % H
        tmp = row_idx // H
        c = tmp % C
        b = tmp // C

        src_c = (c - s1) % C
        src_h = (h - s2) % H

        src_off = b * CHW + src_c * HW + src_h * W
        dst_off = row_idx * W

        offs_w = tl.arange(0, W)
        xv = tl.load(X + src_off + offs_w)
        yv = tl.sigmoid(xv)
        tl.store(OUT + dst_off + offs_w, yv)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        s1, s2 = self.shift_amount
        x = x.contiguous()
        out = torch.empty_like(x)

        RPP = 16  # rows per program
        total_rows = B * C * H
        grid = (total_rows // RPP,)

        _roll_sigmoid_kernel[grid](
            x, out,
            s1=s1, s2=s2,
            C=C, H=H, W=W, B=B,
            RPP=RPP,
        )
        return out

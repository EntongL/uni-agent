import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_flat(X, OUT,
                       N, C, H, W,
                       shift_c, shift_h,
                       HW, CHW,
                       TOTAL,
                       BS: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BS + tl.arange(0, BS)
    mask = offsets < TOTAL

    # Decompose flat output index into (n, c, h, w)
    w = offsets % W
    t1 = offsets // W
    h = t1 % H
    t2 = t1 // H
    c = t2 % C
    n = t2 // C

    # Circular roll indices (ensure positive)
    in_c = (c - shift_c + C) % C
    in_h = (h - shift_h + H) % H

    # Compute input flat index
    in_flat = n * CHW + in_c * HW + in_h * W + w

    vals = tl.load(X + in_flat, mask=mask)
    res = tl.sigmoid(vals)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        N, C, H, W = x.shape
        shift_c, shift_h = self.shift_amount
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)
        HW = H * W
        CHW = C * HW
        TOTAL = N * C * H * W

        # Choose BS so that grid = cdiv(TOTAL, BS) <= 65535
        # TOTAL = 134217728, BS=4096 -> grid=32768
        BS = 4096
        grid_size = triton.cdiv(TOTAL, BS)
        _roll_sigmoid_flat[(grid_size,)](
            x_contig, out,
            N, C, H, W,
            shift_c, shift_h,
            HW, CHW,
            TOTAL,
            BS=BS,
        )
        return out

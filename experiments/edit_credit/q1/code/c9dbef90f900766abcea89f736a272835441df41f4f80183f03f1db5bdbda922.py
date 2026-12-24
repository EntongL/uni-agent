import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_kernel(X, OUT,
                         N, C, H, W,
                         shift_c, shift_h,
                         HW, CHW,
                         TOTAL,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total_tiles = (TOTAL + BLOCK_SIZE - 1) // BLOCK_SIZE

    for tile_idx in range(pid, total_tiles, num_progs):
        offsets = tile_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < TOTAL

        # Decompose flat output index into (n, c, h, w)
        w = offsets % W
        tmp = offsets // W
        h = tmp % H
        tmp2 = tmp // H
        c = tmp2 % C
        n = tmp2 // C

        # Rolled input indices (circular shift)
        in_c = (c - shift_c) % C
        in_h = (h - shift_h) % H

        # Input flat index
        in_flat = n * CHW + in_c * HW + in_h * W + w

        vals = tl.load(X + in_flat, mask=mask)
        vals = tl.sigmoid(vals)
        tl.store(OUT + offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        N, C, H, W = x.shape
        shift_c, shift_h = self.shift_amount
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)
        TOTAL = N * C * H * W
        HW = H * W
        CHW = C * HW
        BLOCK_SIZE = 1024
        grid = (256,)
        _roll_sigmoid_kernel[grid](
            x_contig, out,
            N, C, H, W,
            shift_c, shift_h,
            HW, CHW,
            TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

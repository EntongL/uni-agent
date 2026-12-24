import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr,
    y_ptr,
    cond_ptr,
    SB, SH, SW,
    SYB, SYH, SYW,
    B, H, W,
    ROWS,
    BLOCK_W: tl.constexpr,
):
    # Reference (immutable):
    #   x = torch.where(x > condition_tensor, x, condition_tensor)   # clamp_min to cond
    #   x = torch.roll(x, shifts=(1, 2), dims=(0, 1))
    # torch.roll with positive shifts s gives y[i] = x[(i - s) % size], so for
    # dims=(0, 1):  y[b, h, w] = x[(b-1) % B, (h-2) % H, w].
    # We compute y[b,h,w] = clamp(x[(b-1)%B, (h-2)%H, w]) directly.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row = pid
    step = nprog
    while row < ROWS:
        b = row // H
        h = row - b * H

        cond = tl.load(cond_ptr)  # 0-d fp32 scalar (condition_tensor)

        w = tl.arange(0, BLOCK_W)
        ws = w.to(tl.int64)

        # rolled source indices (same-location for 2D/1D, wrap for 3D)
        sb = b - 1
        sb = tl.where(sb < 0, sb + B, sb)
        sh = h - 2
        sh = tl.where(sh < 0, sh + H, sh)

        off = sb * SB + sh * SH + ws * SW
        x_vals = tl.load(x_ptr + off)
        y_vals = tl.where(x_vals > cond, x_vals, cond)

        dst_off = b * SYB + h * SYH + ws * SYW
        tl.store(y_ptr + dst_off, y_vals)

        row += step


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        nd = x.dim()
        if nd == 3:
            B, H, W = x.shape
        elif nd == 2:
            B, H, W = 1, x.shape[0], x.shape[1]
        elif nd == 1:
            B, H, W = 1, 1, x.shape[0]
        else:
            B, H, W = 1, 1, x.numel()

        cond = torch.as_tensor(float(self.condition_tensor)).to(device=x.device, dtype=x.dtype)
        y = torch.empty_like(x)
        ROWS = B * H
        BLOCK_W = triton.next_power_of_2(W)

        grid = (256,)
        _where_roll_kernel[grid](
            x, y, cond,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            B, H, W,
            ROWS,
            BLOCK_W=BLOCK_W,
        )
        return y

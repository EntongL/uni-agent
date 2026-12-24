import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr, out_ptr,
    B, H, W,
    cond,
    si, sj,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // W          # output spatial row in [0, H)
    col = pid % W           # output spatial col in [0, W)

    # out[b][i][j] = max(x[(b - si) % B][(i - sj) % H][j], cond)
    b_ = (row - si) % B
    i_ = (col - sj) % H

    in_base = x_ptr + (b_ * H + i_) * W
    out_base = out_ptr + (row * H + col) * W

    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    v = tl.load(in_base + offs, mask=mask)
    v = tl.maximum(v, cond)
    tl.store(out_base + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        si, sj = int(self.shift[0]), int(self.shift[1])
        cond = float(self.condition_tensor)
        out = torch.empty_like(x)
        grid = (B * H * W,)
        BLOCK_W = triton.next_power_of_2(W)
        _where_roll_kernel[grid](
            x, out, B, H, W,
            cond, si, sj,
            BLOCK_W=BLOCK_W,
        )
        return out

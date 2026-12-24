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
    total = B * H * W
    start = tl.program_id(0)
    step = tl.num_programs(0)

    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    for row in range(start, total, step):
        i = row // (H * W)
        r = row % (H * W)
        j = r // W
        k = r % W

        # source position for output (i, j, k) after roll(shift=(si,sj), dims=(0,1))
        si_ = (i - si) % B
        sj_ = (j - sj) % H

        base = x_ptr + (si_ * H + sj_) * W + k
        v = tl.load(base + offs, mask=mask)
        v = tl.maximum(v, cond)
        tl.store(out_ptr + row * W + offs, v, mask=mask)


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
        grid = (256,)
        BLOCK_W = triton.next_power_of_2(W)
        _where_roll_kernel[grid](
            x, out, B, H, W,
            cond, si, sj,
            BLOCK_W=BLOCK_W,
        )
        return out

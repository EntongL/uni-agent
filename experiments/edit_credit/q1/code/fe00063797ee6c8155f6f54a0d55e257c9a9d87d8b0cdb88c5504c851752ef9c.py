import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_roll_kernel(
    x_ptr, out_ptr,
    B, H, W,
    condition,
    shift_b, shift_h,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # output linear index -> (ob, oh, ow)
    ow = offs % W
    tmp = offs // W
    oh = tmp % H
    ob = tmp // H

    # roll(x, shifts=(sb,sh), dims=(0,1)): out[ob,oh,ow] = x[(ob-sb)%B, (oh-sh)%H, ow]
    src_b = (ob - shift_b) % B
    src_h = (oh - shift_h) % H

    src = src_b * (H * W) + src_h * W + ow
    val = tl.load(x_ptr + src)
    val = tl.maximum(val, condition)
    tl.store(out_ptr + offs, val)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        nblocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (nblocks,)
        shift_b = int(self.shift[0]) % B
        shift_h = int(self.shift[1]) % H
        cond = float(self.condition_tensor)
        _clamp_roll_kernel[grid](
            x, out, B, H, W, cond, shift_b, shift_h,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

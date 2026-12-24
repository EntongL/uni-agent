import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, out_ptr, total, condition, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask)
    val = tl.maximum(val, condition)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        cond = float(self.condition_tensor)

        # where(x > condition, x, condition) in Triton
        w = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        nblocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _clamp_kernel[(nblocks,)](x, w, total, cond, BLOCK_SIZE=BLOCK_SIZE)

        # roll shifts=(sb,sh) dims=(0,1) done as two robust steps
        sb = int(self.shift[0]) % B
        sh = int(self.shift[1]) % H

        # dim 1 (contiguous) via torch.roll
        r1 = torch.roll(w, shifts=sh, dims=1)

        # dim 0 (stride 65536) via torch.cat of slices
        if sb == 0:
            return r1
        tail = r1[B - sb:]
        head = r1[: B - sb]
        return torch.cat([tail, head], dim=0)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr, out_ptr,
    N, H, W,
    sh0, sh1,
    condition,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # output index -> input index (reverse of torch.roll with positive shifts)
    b = offs // (H * W)
    r = (offs // W) % H
    c = offs % W

    in_b = (b - sh0) % N
    in_r = (r - sh1) % H
    in_c = c

    src = in_b * (H * W) + in_r * W + in_c
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    y = tl.where(x > condition, x, condition)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        N, H, W = x.shape
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        cond = self.condition_tensor.item()
        sh0 = int(self.shift[0]) % N
        sh1 = int(self.shift[1]) % H
        _where_roll_kernel[grid](
            x, out, N, H, W, sh0, sh1, cond,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

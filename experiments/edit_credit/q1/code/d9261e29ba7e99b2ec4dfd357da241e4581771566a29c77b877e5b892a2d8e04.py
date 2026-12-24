import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements = N * H * W (channel dim is 1)
    total = N * H * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # linear index over (N, H, W)
    n = offs // (H * W)
    rem = offs % (H * W)
    h = rem // W
    w = rem % W
    # source index: roll shifts=(1,2) dims=(2,3)
    # out[n,h,w] = x[n, (h-1)%H, (w-2)%W]
    src_h = (h - 1) % H
    src_w = (w - 2) % W
    src_off = n * (H * W) + src_h * W + src_w
    val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    val = tl.ceil(val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        # shape is (N, C, H, W) with C == 1
        N = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        out = torch.empty_like(x)
        total = N * C * H * W
        BLOCK = 1024
        grid = (256,)
        _ceil_roll_kernel[grid](
            x, out, N * C, H, W, BLOCK=BLOCK,
            num_warps=4,
        )
        return out

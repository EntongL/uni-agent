import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    total = N * H * W
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        n = offs // (H * W)
        rem = offs % (H * W)
        h = rem // W
        w = rem % W
        # roll shifts=(1,2) dims=(2,3): out[n,h,w] = x[n,(h-1), (w-2)]
        # wrapped-in regions are zero-filled
        valid = (h >= 1) & (w >= 2)
        src_h = h - 1
        src_w = w - 2
        src_off = n * (H * W) + src_h * W + src_w
        val = tl.load(x_ptr + src_off, mask=mask & valid, other=0.0)
        val = tl.ceil(val)
        val = tl.where(valid, val, 0.0)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _ceil_roll_kernel[grid](
            x, out, N * C, H, W, BLOCK=BLOCK,
            num_warps=4,
        )
        return out

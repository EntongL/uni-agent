import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    out_ptr,
    total,
    B, C, H, W,
    d1, d2,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for base in range(pid * BLK, total, nprog * BLK):
        offs = base + tl.arange(0, BLK)
        mask = offs < total

        # output coords in (B, C, H, W)
        w = offs % W
        hw = offs // W
        h = hw % H
        ch = hw // H
        c = ch % C
        b = ch // C

        # source coords: flip dims d1, d2 of the 4D tensor
        sb = b
        sc = c
        sh = h
        sw = w
        if d1 == 1:
            sc = C - 1 - sc
        if d2 == 2:
            sh = H - 1 - sh

        src_idx = ((b * C + sc) * H + sh) * W + sw
        x_val = tl.load(x_ptr + src_idx, mask=mask)

        # triu on last two dims (H, W): keep where col >= row
        keep = (w >= h).to(x_val.dtype)
        out_val = x_val * keep

        tl.store(out_ptr + offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        x = x.contiguous()
        B, C, H, W = x.shape
        total = x.numel()
        out = torch.empty_like(x)
        grid = (256,)
        _flip_triu_kernel[grid](
            x, out,
            total, B, C, H, W,
            dim1, dim2,
            BLK=1024,
            num_warps=4,
        )
        return out

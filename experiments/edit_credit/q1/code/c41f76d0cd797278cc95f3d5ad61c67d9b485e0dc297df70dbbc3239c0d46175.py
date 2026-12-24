import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, OUT, N, HW, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    base = tl.arange(0, BLOCK_SIZE)
    off = tile * BLOCK_SIZE + base
    rb = N - 1 - b
    in_ptr = X + rb * HW + off
    val = tl.load(in_ptr, mask=off < HW)
    y = tl.sigmoid(val)
    out_ptr = OUT + b * HW + off
    tl.store(out_ptr, y, mask=off < HW)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        if x.dim() == 3:
            B, H, W = shp
            N = B
            HW = H * W
        else:
            N = x.numel()
            HW = 1
        out = torch.empty_like(x)
        if HW == 0:
            return out
        BLOCK_SIZE = 256
        tiles = (HW + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (N, tiles)
        _flip_sigmoid_kernel[grid](x, out, N, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(shp)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr,
                       NCHW, C, H, W, HW,
                       BLOCK_SIZE: tl.constexpr):
    # 2D grid: axis0 -> spatial tiles, axis1 -> channel
    tile = tl.program_id(0)
    ch = tl.program_id(1)
    base = ch * HW
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask)
    t = 2.0 * x
    e = tl.exp(t)
    em = tl.exp(-t)
    tanh_x = (e - em) / (e + em)
    w = tl.load(w_ptr + ch)
    res = tl.where(tanh_x >= 0.0, tanh_x, w * tanh_x)
    tl.store(out_ptr + base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        if x.dim() == 4:
            B, C, H, W = shape
            HW = H * W
        elif x.dim() == 3:
            B, C, H = shape
            W = 1
            HW = H
        else:
            B, C = x.shape
            H = W = 1
            HW = 1
        NCHW = x.numel()
        BLOCK_SIZE = 128
        tiles_per_ch = triton.cdiv(HW, BLOCK_SIZE)
        grid = (tiles_per_ch, C)
        _tanh_prelu_kernel[grid](x, self.prelu.weight, out,
                                 NCHW, C, H, W, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr,
                       HW,
                       BLOCK_SIZE: tl.constexpr):
    # 2D grid: axis0 -> spatial tiles, axis1 -> channel
    tile = tl.program_id(0)
    ch = tl.program_id(1)
    base = ch * HW
    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    xf = tl.load(x_ptr + base + offs, mask=mask).to(tl.float32)
    # per-channel PReLU parameter
    a = tl.load(w_ptr + ch).to(tl.float32)

    # tanh(x) in fp32, stable: tanh(x) = (e^{2x} - e^{-2x}) / (e^{2x} + e^{-2x} + 2)
    ep = tl.exp(2.0 * xf)
    en = tl.exp(-2.0 * xf)
    t = (ep - en) / (ep + en + 2.0)

    # per-channel PReLU relu-gate on 2*tanh(x) (a == -1 => 2*tanh(x))
    y = 2.0 * t
    relu_y = tl.where(y > 0.0, y, 0.0)
    res = y - a * relu_y

    tl.store(out_ptr + base + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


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
            HW = H
        else:
            B, C = x.shape
            HW = 1
        BLOCK_SIZE = 128
        tiles_per_ch = triton.cdiv(HW, BLOCK_SIZE)
        grid = (tiles_per_ch, C)
        _tanh_prelu_kernel[grid](x, self.prelu.weight, out,
                                 HW, BLOCK_SIZE=BLOCK_SIZE)
        return out

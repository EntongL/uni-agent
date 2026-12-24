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
    x = tl.load(x_ptr + base + offs, mask=mask)

    # torch.tanh(x) computed via expm1 (exact, stable on all dtypes):
    #   tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2m1 = tl.expm1(2.0 * x)
    tanh_x = e2m1 / (e2m1 + 2.0)

    # torch.nn.functional.prelu: y = (a + 1) * x - a * relu(x)
    a = tl.load(w_ptr + ch)
    relu_x = tl.where(tanh_x > 0.0, tanh_x, 0.0)
    res = (a + 1.0) * tanh_x - a * relu_x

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

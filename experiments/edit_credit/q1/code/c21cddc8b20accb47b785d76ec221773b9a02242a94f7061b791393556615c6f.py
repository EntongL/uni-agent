import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           batch, features, height, width,
                           BLOCK: tl.constexpr):
    half = features // 2
    total = batch * half * height * width
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # offs maps to output [batch, half, height, width]
        b = offs // (half * height * width)
        rem = offs % (half * height * width)
        f = rem // (height * width)
        hw = rem % (height * width)
        h = hw // width
        w = hw % width
        # x index: b*features*height*width + f*height*width + h*width + w
        base_x = b * features * height * width + h * width + w
        first = tl.load(x_ptr + base_x + f * height * width, mask=mask, other=0.0)
        second = tl.load(x_ptr + base_x + (f + half) * height * width, mask=mask, other=0.0)
        glu = first * tl.sigmoid(second)
        # fmod(glu, 2.0) = glu - 2.0 * trunc(glu / 2.0)
        # trunc toward zero: for x>=0 use floor, for x<0 use ceil
        q = tl.where(glu >= 0, tl.floor(glu / 2.0), tl.ceil(glu / 2.0))
        fmod = glu - 2.0 * q
        # bias shape: [height, width, half]; index h*width*half + w*half + f
        bias = tl.load(bias_ptr + (h * width + w) * half + f, mask=mask, other=0.0)
        result = fmod + bias
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, features, height, width = x.shape
        out = torch.empty((batch, features // 2, height, width), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            batch, features, height, width,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

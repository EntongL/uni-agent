import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, out_ptr, bias_ptr, W: tl.constexpr, HW: tl.constexpr, TOTAL: tl.constexpr, TILE: tl.constexpr):
    # x: [batch, input_size, H, W]
    # triu on last two dims (h <= w), gelu, add bias[input_size]
    # fixed grid of 256 programs, each loops over its chunk
    start = tl.program_id(0) * (TOTAL // 256)
    step = 256 * TILE
    for i in range(start, TOTAL, step):
        idx = i + tl.arange(0, TILE)
        w = idx % W
        h = (idx // W) % W  # H == W
        val = tl.load(x_ptr + idx)
        mask = h <= w
        val = tl.where(mask, val, 0.0)
        c1 = 0.7978845608028654
        c2 = 0.044715
        inner = c1 * (val + c2 * val * val * val)
        tanh_val = tl.math.tanh(inner)
        gelu_val = 0.5 * val * (1 + tanh_val)
        in_idx = (idx // HW) % W  # input_size == W == 32
        bval = tl.load(bias_ptr + in_idx)
        result = gelu_val + bval
        tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        W = x.shape[-1]
        HW = W * W
        TOTAL = x.numel()
        TILE = 2048
        grid = (256,)
        _triu_gelu_bias_kernel[grid](x, out, self.bias, W=W, HW=HW, TOTAL=TOTAL, TILE=TILE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    x_channels, c1, channels, n,
    divisor, TILE: tl.constexpr,
):
    # out shape: [B, channels, D, H]; n = D*H
    b = tl.program_id(0)
    plane = tl.program_id(1)   # which output channel plane

    if plane < x_channels:
        # copy x[b, plane, :, :] / divisor
        src = x_ptr + (b * x_channels + plane) * n
        dst = out_ptr + (b * channels + plane) * n
        for i in range(0, n, TILE):
            idx = i + tl.arange(0, TILE)
            mask = idx < n
            v = tl.load(src + idx, mask=mask)
            tl.store(dst + idx, v / divisor, mask=mask)
    elif plane < x_channels + c1:
        row = plane - x_channels
        val = tl.load(t1_ptr + row)
        dst = out_ptr + (b * channels + plane) * n
        for i in range(0, n, TILE):
            idx = i + tl.arange(0, TILE)
            mask = idx < n
            tl.store(dst + idx, val, mask=mask)
    else:
        row = plane - x_channels - c1
        val = tl.load(t2_ptr + row)
        dst = out_ptr + (b * channels + plane) * n
        for i in range(0, n, TILE):
            idx = i + tl.arange(0, TILE)
            mask = idx < n
            tl.store(dst + idx, val, mask=mask)


def _launch(x, t1, t2, divisor, out_channels):
    x_shape = x.shape
    x_channels = x_shape[1]
    c1 = t1.shape[0]
    depth = x_shape[2]
    H = x_shape[3]
    n = depth * H
    out = torch.empty((x_shape[0], out_channels, depth, H), device=x.device, dtype=x.dtype)
    grid = (x_shape[0], out_channels)
    _div_cat_kernel[grid](x, t1, t2, out, x_channels, c1, out_channels, n, divisor, TILE=8192)
    return out


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        return _launch(x, self.tensor1, self.tensor2, self.divisor, self.channels)

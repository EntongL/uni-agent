import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_channels, height, width, plane, planes_per_tile,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)

    # PReLU weight: single shared parameter (num_parameters=1), index 0
    w = tl.load(weight_ptr)
    # bias (in_channels,1,1) -> per channel
    b = tl.load(bias_ptr + pid_c)

    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # Flat per-(b,c) plane index; loop tiles across planes with num_programs(0).
    # planes_per_tile divides in_channels evenly (total_planes % in_channels == 0),
    # so every plane in this pid_c's group is a valid plane -> uniform loop, no guard.
    plane0 = pid_c * planes_per_tile
    hmask = h_off < height
    wmask = w_off < width
    tile_mask = hmask[:, None] & wmask[None, :]

    for i in tl.range(0, planes_per_tile):
        plane_idx = plane0 + i
        # element (b, c, h, w): b*in_channels*height*width + c*height*width + h*width + w
        base = x_ptr + plane_idx * plane + h_off[:, None] * width + w_off[None, :]
        x = tl.load(base, mask=tile_mask, other=0.0)
        # PReLU
        y = tl.where(x > 0, x, x * w)
        # tril: zero where col > row (last two dims h, w)
        y = tl.where(w_off[None, :] <= h_off[:, None], y, 0.0)
        # add per-channel bias
        y = y + b
        tl.store(base, y, mask=tile_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        # Share the exact PReLU weight and bias the reference Model constructs so the
        # kernel is compared against the reference instance's parameters.
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        batch, in_channels, height, width = x.shape
        weight = self.prelu.weight
        bias = self.bias.view(-1)

        BLOCK_H = 16
        BLOCK_W = 16
        tiles_h = triton.cdiv(height, BLOCK_H)
        tiles_w = triton.cdiv(width, BLOCK_W)
        total_planes = batch * in_channels
        planes_per_tile = (total_planes + in_channels - 1) // in_channels

        grid = (tiles_h, tiles_w, in_channels)
        _prelu_tril_bias_kernel[grid](
            x, weight, bias, out,
            in_channels, height, width, height * width,
            planes_per_tile,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out

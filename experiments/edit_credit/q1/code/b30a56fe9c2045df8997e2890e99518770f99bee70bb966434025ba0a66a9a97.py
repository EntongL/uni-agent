import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, weight_ptr, channels, hw, HW_TILE: tl.constexpr, C_TILE: tl.constexpr):
    b = tl.program_id(0)
    w = tl.load(weight_ptr)
    hw_tile_size = HW_TILE
    for hw_start in range(0, hw, hw_tile_size):
        hw_offs = hw_start + tl.arange(0, HW_TILE)
        hw_mask = hw_offs < hw
        c_offs = tl.arange(0, C_TILE)
        c_mask = c_offs < channels
        indices = b * channels * hw + c_offs[:, None] * hw + hw_offs[None, :]
        mask2d = c_mask[:, None] & hw_mask[None, :]
        x_tile = tl.load(x_ptr + indices, mask=mask2d, other=0.0)
        y_tile = tl.where(x_tile > 0, x_tile, w * x_tile)
        sq_sum = tl.sum(y_tile * y_tile, axis=0)
        norm = tl.sqrt(sq_sum)
        norm = tl.where(norm == 0, 1, norm)
        y_norm = y_tile / norm[None, :]
        tl.store(out_ptr + indices, y_norm, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        hw = height * width
        grid = (batch_size,)
        _prelu_normalize_kernel[grid](x, out, self.weight, channels, hw, HW_TILE=64, C_TILE=32)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_hw_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    scaling_factor,
    HWBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    hw_tiles_per_b = tl.cdiv(H * W, HWBLK)
    b = pid // hw_tiles_per_b
    tile = pid % hw_tiles_per_b

    hw0 = tile * HWBLK
    hw_off = hw0 + tl.arange(0, HWBLK)
    hw_mask = hw_off < H * W
    hh = hw_off
    h2 = hh // W
    w2 = hh % W

    # reduce max over channels for each of the HWBLK hw positions
    max_tile = tl.full((HWBLK,), float("-inf"), tl.float32)
    c = 0
    while c < C:
        addr = (b * C * H * W) + c * (H * W) + hh
        vals = tl.load(x_ptr + addr, mask=hw_mask)
        max_tile = tl.maximum(max_tile, vals)
        c += 1

    # compute out for all channels at these hw positions
    c = 0
    while c < C:
        addr = (b * C * H * W) + c * (H * W) + hh
        xv = tl.load(x_ptr + addr, mask=hw_mask)
        res = xv * scaling_factor * max_tile
        tl.store(out_ptr + addr, res, mask=hw_mask)
        c += 1


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        HWBLK = 64
        hw_tiles = triton.cdiv(H * W, HWBLK)
        grid = (B * hw_tiles,)

        _max_multiply_hw_kernel[grid](
            x, out, B, C, H, W,
            self.scaling_factor,
            HWBLK=HWBLK,
        )
        return out

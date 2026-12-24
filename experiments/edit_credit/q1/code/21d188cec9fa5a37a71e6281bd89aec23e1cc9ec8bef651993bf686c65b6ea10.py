import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    x_ptr,
    out_ptr,
    B, C, L, Lp,
    TILE_L: tl.constexpr,
):
    row = tl.program_id(0)          # b * C + c
    tile = tl.program_id(1)
    offs_tile = tile * TILE_L
    offs_out = offs_tile + tl.arange(0, TILE_L)

    valid_out = offs_out < Lp
    in_pos = offs_out - 2
    valid_in = (in_pos >= 0) & (in_pos < L)

    base = row * L
    x_ptrs = x_ptr + base + in_pos
    val = tl.load(x_ptrs, mask=valid_in, other=0.0)
    val = tl.maximum(val, 0.0)

    out_base = row * Lp
    tl.store(out_ptr + out_base + offs_out, val, mask=valid_out)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        TILE_L = 128
        grid = (B * C, triton.cdiv(Lp, TILE_L))
        _relu_pad1d_kernel[grid](x, out, B, C, L, Lp, TILE_L=TILE_L)
        return out

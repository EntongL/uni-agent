import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_to1_unsqueeze_kernel(
    x_ptr,
    out_ptr,
    batch_size, in_channels, width,
    TILE_W: tl.constexpr,
):
    row = tl.program_id(0)  # b * in_channels + c
    b = row // in_channels
    c = row % in_channels

    base = x_ptr + row * width
    offs = tl.arange(0, TILE_W)
    acc = tl.zeros((TILE_W,), dtype=x_ptr.dtype.element_ty)
    nacc = 0
    for start in range(0, width, TILE_W):
        col = start + offs
        mask = col < width
        acc += tl.load(base + col, mask=mask)
        nacc += tl.sum(tl.where(mask, 1, 0).to(x_ptr.dtype.element_ty))
    # mean over width; nacc equals width here
    mean_val = tl.sum(acc) / tl.sum(tl.where(tl.arange(0, TILE_W) < width, 1, 0).to(x_ptr.dtype.element_ty))

    # output shape (batch, in_channels, 1, 1); element (b, c, 0, 0) at b*in_channels*1*1 + c
    optr = out_ptr + (b * in_channels + c)
    tl.store(optr, tl.full((1,), mean_val, dtype=x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out = torch.empty((batch_size, in_channels, 1, 1), device=x.device, dtype=x.dtype)

        TILE_W = 256
        if width <= TILE_W:
            TILE_W_pow2 = max(triton.next_power_of_2(width), 1)
        else:
            TILE_W_pow2 = TILE_W
        _adaptive_avg_pool1d_to1_unsqueeze_kernel[(batch_size * in_channels,)](
            x, out, batch_size, in_channels, width, TILE_W=TILE_W_pow2
        )
        return out

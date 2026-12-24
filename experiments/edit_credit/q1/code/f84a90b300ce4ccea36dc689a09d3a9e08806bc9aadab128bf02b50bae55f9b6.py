import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_to1_unsqueeze_kernel(
    x_ptr,
    out_ptr,
    batch_size, in_channels, width,
    inv_width,
    TILE_W: tl.constexpr,
):
    row = tl.program_id(0)  # b * in_channels + c
    b = row // in_channels
    c = row % in_channels

    base = x_ptr + row * width
    offs = tl.arange(0, TILE_W)
    acc = tl.zeros((TILE_W,), dtype=x_ptr.dtype.element_ty)
    for start in tl.range(0, width, TILE_W):
        col = start + offs
        mask = col < width
        acc += tl.load(base + col, mask=mask, other=0.0)
    mean_val = tl.sum(acc) * inv_width

    optr = out_ptr + (b * in_channels + c)
    tl.store(optr, tl.full((1,), mean_val, dtype=x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out = torch.empty((batch_size, in_channels, 1, 1), device=x.device, dtype=x.dtype)

        TILE_W = max(min(triton.next_power_of_2(width), 256), 1)
        _adaptive_avg_pool1d_to1_unsqueeze_kernel[(batch_size * in_channels,)](
            x, out, batch_size, in_channels, width, 1.0 / width, TILE_W=TILE_W
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_unsqueeze_kernel(
    X_ptr, OUT_ptr,
    batch_size, in_channels, width,
    BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // in_channels
    c = pid_bc % in_channels

    # Pointer to the start of this (b, c) row
    row_ptr = X_ptr + (b * in_channels + c) * width

    # Accumulate sum over width dimension in tiles
    _acc = tl.zeros((BLOCK_W,), dtype=X_ptr.dtype.element_ty)
    for start in tl.range(0, width, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        mask = cols < width
        vals = tl.load(row_ptr + cols, mask=mask)
        _acc += vals

    # Sum all elements in the block
    total = tl.sum(_acc, axis=0)
    result = total / width

    # Output shape: (batch_size, in_channels, 1, 1)
    # Flatten index: ((b * in_channels + c) * 1 + 0) * 1 + 0 = b * in_channels + c
    out_idx = b * in_channels + c
    tl.store(OUT_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        x_shape = x.shape
        x_dtype = x.dtype

        # Output shape: (batch_size, in_channels, 1, 1)
        out = torch.empty((batch_size, in_channels, 1, 1), dtype=x_dtype, device=x.device)

        BLOCK_W = tr.next_power_of_2(width)
        # One program per (batch, channel) pair
        grid = (batch_size * in_channels,)

        _adaptive_avg_pool1d_unsqueeze_kernel[grid](
            x, out,
            batch_size, in_channels, width,
            BLOCK_W=BLOCK_W,
        )

        return out

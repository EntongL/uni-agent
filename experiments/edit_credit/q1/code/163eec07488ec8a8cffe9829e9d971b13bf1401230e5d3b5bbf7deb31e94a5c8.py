import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_unsqueeze_kernel(
    X_ptr,
    OUT_ptr,
    batch_size,
    in_channels,
    width,
    BLOCK_SIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // in_channels
    c = pid_bc % in_channels

    base = X_ptr + (b * in_channels + c) * width

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < width
    vals = tl.load(base + offsets, mask=mask)
    result = tl.sum(vals) / width

    out_idx = (b * in_channels + c)
    tl.store(OUT_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        x_contig = x.contiguous()
        out_shape = (batch_size, in_channels, 1, 1)
        out = torch.empty(out_shape, dtype=x_contig.dtype, device=x_contig.device)

        BLOCK_SIZE = triton.next_power_of_2(width)
        grid = (batch_size * in_channels,)

        _adaptive_avg_pool1d_unsqueeze_kernel[grid](
            x_contig,
            out,
            batch_size,
            in_channels,
            width,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

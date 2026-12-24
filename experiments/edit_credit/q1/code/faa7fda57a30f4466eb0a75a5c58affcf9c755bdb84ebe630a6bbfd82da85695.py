import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avg_pool_mean_kernel(
    X_ptr, OUT_ptr,
    batch_size, in_channels, width,
    BLOCK_SIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // in_channels
    c = pid_bc % in_channels

    base = X_ptr + (b * in_channels + c) * width

    acc = tl.zeros((), dtype=X_ptr.dtype.element_ty)
    for start in range(0, width, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < width
        vals = tl.load(base + offsets, mask=mask, other=0.0)
        acc += tl.sum(vals, axis=0)

    mean_val = acc / width

    # Output shape: (batch_size, in_channels, 1, 1)
    # out[b, c, 0, 0] = mean_val
    out_idx = (b * in_channels + c)
    tl.store(OUT_ptr + out_idx, mean_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        x = x.contiguous()
        out = torch.empty((batch_size, in_channels, 1, 1), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = min(triton.next_power_of_2(width), 1024)

        grid = (batch_size * in_channels,)
        _avg_pool_mean_kernel[grid](
            x, out,
            batch_size, in_channels, width,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

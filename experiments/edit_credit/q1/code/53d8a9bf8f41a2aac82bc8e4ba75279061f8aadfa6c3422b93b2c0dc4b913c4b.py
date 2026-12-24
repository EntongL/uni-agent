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

    x_base = X_ptr + (b * in_channels + c) * width
    acc = tl.zeros((BLOCK_W,), dtype=X_ptr.dtype.element_ty)
    for w_start in range(0, width, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        mask = w_offsets < width
        vals = tl.load(x_base + w_offsets, mask=mask)
        acc += vals
    result = tl.sum(acc) / width
    out_idx = ((b * in_channels + c) * 1 + 0) * 1 + 0
    tl.store(OUT_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        out_shape = (batch_size, in_channels, 1, 1)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(width)
        grid = (batch_size * in_channels,)
        _adaptive_avg_pool1d_unsqueeze_kernel[grid](
            x, out,
            batch_size, in_channels, width,
            BLOCK_W=BLOCK_W,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avg_pool_mean_kernel(
    X_ptr, OUT_ptr,
    in_channels, width,
    BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // in_channels
    c = pid_bc % in_channels

    base = X_ptr + (b * in_channels + c) * width
    total = tl.zeros((BLOCK_W,), dtype=X_ptr.dtype.element_ty)
    for w_start in range(0, width, BLOCK_W):
        w_offsets = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offsets < width
        x_vals = tl.load(base + w_offsets, mask=w_mask, other=0.0)
        total += x_vals

    mean_val = tl.sum(total, axis=0) / width

    # Output shape: (batch_size, in_channels, 1, 1)
    # OUT index: b * in_channels + c
    out_idx = b * in_channels + c
    tl.store(OUT_ptr + out_idx, mean_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        x_contig = x.contiguous()

        out_2d = torch.empty((batch_size, in_channels), device=x.device, dtype=x.dtype)

        BLOCK_W = 256

        grid = (batch_size * in_channels,)
        _avg_pool_mean_kernel[grid](
            x_contig, out_2d,
            in_channels, width,
            BLOCK_W=BLOCK_W,
        )

        # pool1d gives (B, C, 1), unsqueeze dim=2 gives (B, C, 1, 1)
        result = out_2d.unsqueeze(2).unsqueeze(2)
        return result

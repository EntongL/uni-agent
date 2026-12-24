import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_unsq_kernel(
    X_ptr, OUT_ptr,
    width,
    in_channels,
    BLOCK_W: tl.constexpr,
):
    # Grid: (batch_size * in_channels,)
    # Each program computes mean over width for one (b,c) slice
    pid = tl.program_id(0)

    base = X_ptr + pid * width

    # Loop over width in blocks
    acc = tl.zeros((BLOCK_W,), dtype=X_ptr.dtype.element_ty)
    for w_start in range(0, width, BLOCK_W):
        offsets = w_start + tl.arange(0, BLOCK_W)
        mask = offsets < width
        vals = tl.load(base + offsets, mask=mask, other=0.0)
        acc += vals

    total = tl.sum(acc, axis=0)
    mean_val = total / width.to(tl.float32)

    # Output: (batch_size, in_channels, 1, 1) -> linear index is pid
    tl.store(OUT_ptr + pid, mean_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        x = x.contiguous()
        out = torch.empty((batch_size, in_channels, 1, 1), dtype=x.dtype, device=x.device)

        BLOCK_W = 256
        grid = (batch_size * in_channels,)
        _adaptive_avgpool1d_unsq_kernel[grid](
            x, out,
            width,
            in_channels,
            BLOCK_W=BLOCK_W,
        )
        return out

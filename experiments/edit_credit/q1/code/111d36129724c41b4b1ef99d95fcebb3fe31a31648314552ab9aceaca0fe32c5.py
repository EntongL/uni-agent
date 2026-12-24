import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    out_width,
    div_factor,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK_W: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    # Each program handles one (batch, channel) row and loops over output width.
    pid = tl.program_id(0)
    n_rows = batch_size * channels
    if pid >= n_rows:
        return
    row = pid
    # pointer to start of this row in x
    x_row = x_ptr + row.to(tl.int64) * WIDTH
    out_row = out_ptr + row.to(tl.int64) * out_width

    out_start = 0
    while out_start < out_width:
        offs = out_start + tl.arange(0, BLOCK_W)
        in_mask = offs < out_width
        # input index for this output block start
        in_base = out_start * STRIDE - PADDING
        # gather the kernel window
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        k = tl.arange(0, KERNEL_SIZE)
        in_idx = in_base[:, None] + k[None, :]  # (BLOCK_W, KERNEL_SIZE)
        # 2D mask combining bounds and row validity, all in 2D form
        valid = (in_idx >= 0) & (in_idx < WIDTH)
        valid = valid & in_mask[:, None]
        vals = tl.load(x_row + in_idx, mask=valid, other=0.0)
        vals = tl.sin(vals)
        acc = tl.sum(vals, axis=1)
        acc = acc / (KERNEL_SIZE * div_factor)
        tl.store(out_row + offs, acc.to(out_ptr.dtype.element_ty), mask=in_mask)
        out_start += BLOCK_W


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        batch_size, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 64
        grid = (batch_size * channels,)
        _sin_avgpool1d_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            out_width,
            self.div_factor,
            WIDTH=width,
            STRIDE=self.stride,
            PADDING=self.padding,
            BLOCK_W=BLOCK_W,
            KERNEL_SIZE=self.kernel_size,
        )
        return out

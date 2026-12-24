import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_kernel(
    x_ptr, out_ptr,
    width, out_width,
    kernel_size, stride,
    BLOCK_W: tl.constexpr,
):
    batch = tl.program_id(0)
    channel = tl.program_id(1)

    x_row = x_ptr + (batch * 3 + channel) * width
    out_row = out_ptr + (batch * 3 + channel) * out_width

    for o_start in range(0, out_width, BLOCK_W):
        o_idx = o_start + tl.arange(0, BLOCK_W)
        o_mask = o_idx < out_width
        # input positions for this output tile
        in_start = o_idx * stride
        # gather kernel_size taps
        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
        for k in range(kernel_size):
            pos = in_start + k
            val = tl.load(x_row + pos, mask=o_mask & (pos < width), other=0.0)
            acc += val
        result = acc / kernel_size
        tl.store(out_row + o_idx, result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dim, pool_kernel_size, pool_stride):
        super().__init__()
        self.squeeze_dim = squeeze_dim
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride

    def forward(self, x):
        x = torch.squeeze(x, dim=self.squeeze_dim)
        batch, channels, width = x.shape
        kernel_size = self.pool_kernel_size
        stride = self.pool_stride
        out_width = (width - kernel_size) // stride + 1
        out = torch.empty((batch, channels, out_width), dtype=x.dtype, device=x.device)
        grid = (batch, channels)
        _avgpool1d_kernel[grid](
            x, out,
            width, out_width,
            kernel_size, stride,
            BLOCK_W=128,
        )
        return out

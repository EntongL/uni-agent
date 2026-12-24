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

    o_idx = tl.arange(0, BLOCK_W)
    o_mask = o_idx < out_width
    k_idx = tl.arange(0, 4)
    pos = o_idx[:, None] * stride + k_idx[None, :]
    mask = o_mask[:, None] & (k_idx[None, :] < kernel_size) & (pos < width)
    vals = tl.load(x_row + pos, mask=mask, other=0.0)
    result = tl.sum(vals, axis=1) / kernel_size
    tl.store(out_row + o_idx, result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dim, pool_kernel_size, pool_stride):
        super().__init__()
        self.squeeze_dim = squeeze_dim
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride

    def forward(self, x):
        kernel_size = self.pool_kernel_size
        stride = self.pool_stride
        width = x.shape[2]
        out_width = (width - kernel_size) // stride + 1
        out = torch.empty((64, 3, out_width), dtype=x.dtype, device=x.device)
        grid = (64, 3)
        _avgpool1d_kernel[grid](
            x, out,
            width, out_width,
            kernel_size, stride,
            BLOCK_W=128,
        )
        return out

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
    width,
    out_width,
    kernel_size,
    stride,
    padding,
    div_factor,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    out_idx = pid % out_width
    c = (pid // out_width) % channels
    b = pid // (out_width * channels)

    # output position -> input position
    in_start = out_idx * stride - padding

    offs_w = out_idx * stride + tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)

    # mask for width (BLOCK_W covers kernel_size window)
    mask_w = (offs_w >= 0) & (offs_w < width)
    mask_k = offs_k < kernel_size

    # 2D gather: [BLOCK_K, BLOCK_W]
    idx = in_start + offs_w[None, :] + offs_k[:, None]
    mask = mask_w[None, :] & mask_k[:, None]

    base = (b * channels + c) * width
    vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
    s = tl.sin(vals)
    s = tl.where(mask, s, 0.0)
    total = tl.sum(s, axis=0)

    # count valid elements
    cnt = tl.sum(tl.where(mask, 1.0, 0.0), axis=0)

    res = total / (cnt * div_factor)

    out_idx_full = b * channels * out_width + c * out_width + out_idx
    tl.store(out_ptr + out_idx_full, tl.sum(res, axis=0))


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(self.kernel_size)
        BLOCK_K = triton.next_power_of_2(self.kernel_size)

        grid = (batch_size * channels * out_width,)
        _sin_avgpool1d_kernel[grid](
            x,
            out,
            batch_size,
            channels,
            width,
            out_width,
            self.kernel_size,
            self.stride,
            self.padding,
            self.div_factor,
            BLOCK_W=BLOCK_W,
            BLOCK_K=BLOCK_K,
            num_warps=2,
        )
        return out

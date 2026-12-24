import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    total_elems,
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
    nprog = tl.num_programs(0)

    offs_w = tl.arange(0, BLOCK_W)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < kernel_size

    for e in range(pid, total_elems, nprog):
        out_idx = e % out_width
        c = (e // out_width) % channels
        b = e // (out_width * channels)

        in_start = out_idx * stride - padding
        base_w = out_idx * stride + offs_w
        mask_w = (base_w >= 0) & (base_w < width)

        idx = in_start + base_w[None, :] + offs_k[:, None]
        mask = mask_w[None, :] & mask_k[:, None]

        base = (b * channels + c) * width
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        s = tl.sin(vals)
        s = tl.where(mask, s, 0.0)
        total = tl.sum(s, axis=0)

        # count_include_pad=True semantics: divide by kernel_size (avoids NaN at padded edges)
        res = total / (kernel_size * div_factor)

        tl.store(out_ptr + e, tl.sum(res, axis=0))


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

        total_elems = batch_size * channels * out_width
        grid = (256,)
        _sin_avgpool1d_kernel[grid](
            x,
            out,
            total_elems,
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

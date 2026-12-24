import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.sin(val), mask=mask)


@triton.jit
def _pool_div_kernel(
    y_ptr,
    out_ptr,
    batch_size,
    channels,
    width,
    ks,
    st,
    pad,
    div_factor,
    out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    n_out = out_width
    total_out = batch_size * channels * n_out

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    batch = offs // (channels * n_out)
    rem = offs % (channels * n_out)
    channel = rem // n_out
    ow = rem % n_out

    base = (batch * channels + channel) * width
    in_start = ow * st - pad

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    cnt = tl.zeros([BLOCK], dtype=tl.float32)

    for k in tl.static_range(8):
        if k < ks:
            pos = in_start + k
            pmask = mask & (pos >= 0) & (pos < width)
            val = tl.load(y_ptr + base + pos, mask=pmask, other=0.0)
            acc += tl.where(pmask, val, 0.0)
            cnt += tl.where(pmask, 1.0, 0.0)

    cnt = tl.where(cnt > 0.0, cnt, 1.0)
    result = (acc / cnt) * (1.0 / div_factor)
    tl.store(out_ptr + offs, result, mask=mask)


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
        y = torch.empty_like(x)
        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)

        n_elements = batch_size * channels * width
        BLOCK1 = 1024
        _sin_kernel[(triton.cdiv(n_elements, BLOCK1),)](
            x,
            y,
            n_elements,
            BLOCK=BLOCK1,
        )

        BLOCK2 = 128
        total_out = batch_size * channels * out_width
        _pool_div_kernel[(triton.cdiv(total_out, BLOCK2),)](
            y,
            out,
            batch_size,
            channels,
            width,
            self.kernel_size,
            self.stride,
            self.padding,
            self.div_factor,
            out_width,
            BLOCK=BLOCK2,
        )
        return out

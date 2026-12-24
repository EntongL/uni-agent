import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    out_width,
    stride,
    padding,
    div_factor,
    kernel_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_rows, npg * BLOCK):
        rows = start + tl.arange(0, BLOCK)
        rmask = rows < n_rows
        # output width per row: floor((width + 2*padding - kernel_size) / stride) + 1
        for oc in range(out_width):
            base = oc * stride - padding
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for k in range(kernel_size):
                pos = base + k
                ok = (pos >= 0) & (pos < width)
                ptrs = x_ptr + rows[:, None] * width + pos
                val = tl.load(ptrs, mask=rmask[:, None] & ok, other=0.0)
                acc += tl.sin(val)
            acc = acc / (kernel_size * div_factor)
            optr = out_ptr + rows * out_width + oc
            tl.store(optr, acc, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        batch, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty(
            (batch, channels, out_width), dtype=x.dtype, device=x.device
        )
        n_rows = batch * channels
        if n_elements := n_rows * out_width == 0:
            return out
        BLOCK = 64
        grid = (256,)
        _sin_avgpool1d_kernel[grid](
            x,
            out,
            n_rows,
            width,
            out_width,
            self.stride,
            self.padding,
            self.div_factor,
            self.kernel_size,
            BLOCK=BLOCK,
        )
        return out

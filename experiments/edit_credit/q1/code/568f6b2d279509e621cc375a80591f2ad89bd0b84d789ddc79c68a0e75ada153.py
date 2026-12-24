import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool_kernel2d(
    x_ptr, out_ptr,
    W, Wout,
    kernel_size, stride, padding,
    div_factor,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)      # over B*C
    wblock = tl.program_id(1)   # over output width blocks
    offs = wblock * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < Wout
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(kernel_size):
        in_idx = stride * offs + k - padding
        m = mask & (in_idx >= 0) & (in_idx < W)
        base = row.to(tl.int64) * W
        vals = tl.load(x_ptr + base + in_idx, mask=m, other=0.0)
        vals = tl.sin(vals)
        acc += vals
    acc = acc / (kernel_size.to(tl.float32) * div_factor)
    out_base = row.to(tl.int64) * Wout
    tl.store(out_ptr + out_base + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        B, C, W = x.shape
        Wout = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((B, C, Wout), device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        grid = (B * C, triton.cdiv(Wout, BLOCK_W))
        _sin_avgpool_kernel2d[grid](
            x, out,
            W, Wout,
            self.kernel_size, self.stride, self.padding,
            self.div_factor,
            BLOCK_W=BLOCK_W,
        )
        return out

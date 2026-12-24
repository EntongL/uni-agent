import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, seq_len,
    kernel_size, stride,
    out_len,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) row
    row = pid
    b = row // channels
    c = row % channels
    row_ptr = x_ptr + (b * channels + c) * seq_len

    for o in range(0, out_len):
        start = o * stride
        # load kernel_size elements, apply floor
        offs = tl.arange(0, BLOCK)
        mask = offs < kernel_size
        vals = tl.load(row_ptr + start + offs, mask=mask, other=0.0)
        vals = tl.floor(vals)
        total = tl.sum(vals, axis=0)
        out_idx = (b * channels + c) * out_len + o
        tl.store(out_ptr + out_idx, total / kernel_size)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, ceil_mode):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.ceil_mode = ceil_mode

    def forward(self, x):
        x = x.contiguous()
        batch, channels, seq_len = x.shape
        ks = self.kernel_size
        st = self.stride
        if self.ceil_mode:
            out_len = (seq_len - ks) // st + 1
        else:
            out_len = (seq_len - ks) // st + 1
        out = torch.empty((batch, channels, out_len), dtype=x.dtype, device=x.device)
        grid = (batch * channels,)
        _floor_avgpool1d_kernel[grid](
            x, out,
            batch, channels, seq_len,
            ks, st,
            out_len,
            BLOCK=16,
        )
        return out

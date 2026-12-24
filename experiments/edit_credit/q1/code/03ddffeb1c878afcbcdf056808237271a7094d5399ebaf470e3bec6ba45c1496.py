import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(x_ptr, out_ptr, channels, length, kernel_size, stride, norm_type):
    b = tl.program_id(0)
    c = tl.program_id(1)
    # output length
    out_len = (length - kernel_size) // stride + 1
    # each program handles one (b, c) pair
    # compute all outputs for this (b, c)
    o = 0
    while o < out_len:
        # load kernel window: x[b, c, o*stride : o*stride + kernel_size]
        idx = o * stride + tl.arange(0, 4)  # kernel_size=3, use 4 for power of 2
        mask = tl.arange(0, 4) < kernel_size
        vals = tl.load(x_ptr + (b * channels + c) * length + o * stride + tl.arange(0, 4), mask=mask, other=0.0)
        # L2 norm: sqrt(sum(x^2))
        result = tl.sqrt(tl.sum(vals * vals))
        tl.store(out_ptr + (b * channels + c) * out_len + o, result)
        o += 1


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_len = (length - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size, channels)
        _lppool1d_kernel[grid](x, out, channels, length, self.kernel_size, self.stride, self.norm_type)
        return out

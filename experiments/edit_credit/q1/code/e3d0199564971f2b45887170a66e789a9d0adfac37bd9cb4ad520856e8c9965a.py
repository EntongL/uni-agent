import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(
    x_ptr, out_ptr,
    batch_size, channels, length,
    kernel_size, stride, norm_type,
    out_length,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) output row
    b = pid // channels
    c = pid % channels

    x_row = x_ptr + (b * channels + c) * length
    out_row = out_ptr + (b * channels + c) * out_length

    for o in range(out_length):
        start = o * stride
        offs = start + tl.arange(0, BLOCK_K)
        mask = offs < length
        vals = tl.load(x_row + offs, mask=mask, other=0.0)
        if norm_type == 1:
            acc = tl.sum(tl.abs(vals))
            result = acc / kernel_size
        elif norm_type == 2:
            acc = tl.sum(vals * vals)
            result = tl.sqrt(acc / kernel_size)
        else:
            acc = tl.sum(tl.abs(vals) ** norm_type)
            result = tl.exp(tl.log(acc) / norm_type) / kernel_size
        tl.store(out_row + o, result)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.norm_type = norm_type
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_length = (length - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_length),
                          device=x.device, dtype=x.dtype)
        grid = (batch_size * channels,)
        _lppool1d_kernel[grid](
            x, out,
            batch_size, channels, length,
            self.kernel_size, self.stride, self.norm_type,
            out_length,
            BLOCK_K=self.kernel_size,
        )
        return out

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(
    x_ptr, out_ptr,
    length, out_length,
    BLOCK_OUT: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
):
    # each program handles one (batch, channel) pair
    idx = tl.program_id(0)
    out_offs = tl.arange(0, BLOCK_OUT)
    out_mask = out_offs < out_length
    # for each output position o, input start = o * STRIDE - PADDING
    # sum over kernel_size positions
    total = tl.zeros([BLOCK_OUT], dtype=x_ptr.dtype.element_ty)
    for k in range(KERNEL_SIZE):
        in_pos = out_offs * STRIDE - PADDING + k
        in_mask = (in_pos >= 0) & (in_pos < length) & out_mask
        gathered = tl.load(x_ptr + idx * length + in_pos, mask=in_mask, other=0)
        # sign: (gathered > 0) - (gathered < 0)
        sgn = (gathered > 0).to(gathered.dtype) - (gathered < 0).to(gathered.dtype)
        total += sgn
    result = total / KERNEL_SIZE
    tl.store(out_ptr + idx * out_length + out_offs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_length = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_length), dtype=x.dtype, device=x.device)
        total = batch_size * channels
        BLOCK_OUT = triton.next_power_of_2(out_length)
        _sign_avgpool1d_kernel[(total,)](
            x, out, length, out_length,
            BLOCK_OUT=BLOCK_OUT,
            KERNEL_SIZE=self.kernel_size, STRIDE=self.stride, PADDING=self.padding,
        )
        return out

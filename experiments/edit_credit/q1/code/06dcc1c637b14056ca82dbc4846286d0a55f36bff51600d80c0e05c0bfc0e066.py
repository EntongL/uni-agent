import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(x_ptr, out_ptr, length, kernel_size, stride, padding,
                           BLOCK_LEN: tl.constexpr):
    # each program handles one (batch, channel) output row
    row = tl.program_id(0)
    # load the input row segment needed for this output row
    # output length = (length + 2*padding - kernel_size) // stride + 1
    out_len = (length + 2 * padding - kernel_size) // stride + 1
    # for each output position, gather kernel_size inputs
    # vectorize over output positions
    out_idx = tl.arange(0, BLOCK_LEN)
    out_mask = out_idx < out_len
    # input position for output i, tap k: i*stride - padding + k
    # sum over k of sign(x[i*stride - padding + k])
    total = tl.zeros((BLOCK_LEN,), dtype=tl.float32)
    for k in range(kernel_size):
        in_pos = out_idx * stride - padding + k
        in_mask = out_mask & (in_pos >= 0) & (in_pos < length)
        vals = tl.load(x_ptr + row * length + in_pos, mask=in_mask, other=0.0)
        total += tl.sign(vals)
    result = total / kernel_size
    tl.store(out_ptr + row * out_len + out_idx, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        batch, channels, length = x.shape
        out_len = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        BLOCK_LEN = 128
        grid = (batch * channels,)
        _sign_avgpool1d_kernel[grid](
            x, out, length, self.kernel_size, self.stride, self.padding,
            BLOCK_LEN=BLOCK_LEN,
        )
        return out

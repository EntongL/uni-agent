import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_bitwise_xor_kernel(x_ptr, bias_ptr, out_ptr,
                             in_channels, hw,
                             BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // hw
    hw_idx = pid % hw
    # load in_channels values at (batch, :, hw_idx)
    x = tl.load(x_ptr + (batch * in_channels + tl.arange(0, BLOCK_HW)) * hw + hw_idx,
                mask=tl.arange(0, BLOCK_HW) < in_channels, other=float('-inf'))
    m = tl.max(x, axis=0)
    b = tl.load(bias_ptr + batch * hw + hw_idx)
    result = tl.bitwise_xor(m.to(tl.int32), b.to(tl.int32))
    tl.store(out_ptr + (batch * hw + hw_idx), result.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, 1, height, width), dtype=torch.float32, device=x.device)
        grid = (batch_size * hw,)
        _max_bitwise_xor_kernel[grid](
            x, self.bias, out, in_channels, hw,
            BLOCK_HW=4,
        )
        return out

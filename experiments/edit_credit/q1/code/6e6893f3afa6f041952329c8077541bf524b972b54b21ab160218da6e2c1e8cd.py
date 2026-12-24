import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(x_ptr, bias_ptr, out_ptr, IN_F, HW,
                          BLOCK_HW: tl.constexpr):
    # x: (batch, in_features, height, width)
    # out: (batch, 1, height, width) = sum over in_features of tanh(x) + bias
    # Each program handles one batch element's (height*width) output.
    b = tl.program_id(0)
    hw_idx = tl.arange(0, BLOCK_HW)
    total = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    for f in range(IN_F):
        row = tl.load(x_ptr + (b * IN_F + f) * HW + hw_idx)
        total += tl.math.tanh(row)
    bias = tl.load(bias_ptr)
    result = total + bias
    tl.store(out_ptr + b * HW + hw_idx, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = bias_shape
        self.register_parameter("bias", nn.Parameter(torch.randn(bias_shape)))

    def forward(self, x):
        batch, in_f, h, w = x.shape
        out = torch.empty((batch, 1, h, w), device=x.device, dtype=x.dtype)
        hw = h * w
        block_hw = _next_pow2(hw)
        grid = (batch,)
        _tanh_sum_bias_kernel[grid](x, self.bias, out, in_f, hw,
                                    BLOCK_HW=block_hw)
        return out

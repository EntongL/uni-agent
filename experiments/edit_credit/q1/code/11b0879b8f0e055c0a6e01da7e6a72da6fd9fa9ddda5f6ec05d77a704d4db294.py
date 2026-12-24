import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(x_ptr, bias_ptr, out_ptr, N, HW, IN_F,
                          BLOCK_HW: tl.constexpr):
    # x: (batch, in_features, height, width)
    # out: (batch, 1, 1) = sum over in_features of tanh(x) + bias
    # Each program handles one batch element.
    b = tl.program_id(0)
    # x[b] is (IN_F, HW). Sum tanh over the IN_F dim.
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for f in range(IN_F):
        # load the (height*width) row for this in_feature
        row = tl.load(x_ptr + (b * IN_F + f) * HW + tl.arange(0, BLOCK_HW))
        total += tl.sum(tl.math.tanh(row))
    bias = tl.load(bias_ptr)
    result = total + bias
    tl.store(out_ptr + b, result)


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
        out = torch.empty((x.shape[0], 1, 1), device=x.device, dtype=x.dtype)
        hw = x.shape[2] * x.shape[3]
        block_hw = _next_pow2(hw)
        grid = (x.shape[0],)
        _tanh_sum_bias_kernel[grid](x, self.bias, out, x.shape[0], hw,
                                    self.in_features, BLOCK_HW=block_hw)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, IF, HW, BLOCK: tl.constexpr):
    # X: [batch, IF, H, W]; Out: [batch, 1, H, W]
    # out[b, 0, h, w] = sum over i of tanh(x[b, i, h, w]) + bias
    b = tl.program_id(0)
    hw_idx = tl.program_id(1)
    # For this batch element and hw position, sum over IF
    total = tl.zeros((1,), dtype=X.dtype.element_ty)
    for i in range(IF):
        # x[b, i, hw_idx] is at b * IF * HW + i * HW + hw_idx
        val = tl.load(X + b * IF * HW + i * HW + hw_idx)
        total += tl.math.tanh(val)
    result = tl.sum(total) + tl.load(Bias)
    tl.store(Out + b * HW + hw_idx, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch, 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        BLOCK = 1
        grid = (batch, hw)
        _tanh_sum_kernel[grid](x, self.bias, out, self.in_features, hw, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(x_ptr, bias_ptr, out_ptr,
                          in_features, hw, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * in_features * hw
    total = tl.zeros((), dtype=tl.float32)
    for f in range(0, in_features):
        hw_off = tl.arange(0, BLOCK)
        vals = tl.load(base + f * hw + hw_off, mask=hw_off < hw, other=0.0)
        total += tl.sum(tl.math.tanh(vals))
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + b, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, in_features, height, width = x.shape
        hw = height * width
        out = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        _tanh_sum_bias_kernel[(batch,)](
            x, self.bias, out, in_features, hw,
            BLOCK=triton.next_power_of_2(hw),
        )
        return out

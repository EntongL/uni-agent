import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, hw, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * in_features * hw
    acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, in_features):
        offs = tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(base + i * hw + offs, mask=mask, other=0.0)
        acc += tl.sum(tl.math.tanh(vals))
    bias_val = tl.load(bias_ptr)
    tl.store(out_ptr + b, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        hw = x.shape[2] * x.shape[3]
        BLOCK = max(16, triton.next_power_of_2(hw))
        _tanh_sum_kernel[(x.shape[0],)](
            x, self.bias, out, self.in_features, hw, BLOCK=BLOCK
        )
        return out

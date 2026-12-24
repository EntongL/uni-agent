import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, hw, BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    x_base = x_ptr + batch * in_features * hw
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for f in range(in_features):
        hw_off = tl.arange(0, BLOCK_HW)
        mask = hw_off < hw
        vals = tl.load(x_base + f * hw + hw_off, mask=mask, other=0.0)
        total += tl.sum(tl.math.tanh(vals))
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + batch, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        in_features = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(hw)
        _tanh_sum_kernel[(batch,)](
            x, self.bias, out, in_features, hw, BLOCK_HW=BLOCK_HW,
        )
        return out

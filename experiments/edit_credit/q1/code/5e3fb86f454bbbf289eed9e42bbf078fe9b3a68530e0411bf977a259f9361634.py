import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, height, width,
                      BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    # x is [batch, in_features, height, width]; sum over dim=1 (in_features)
    # result per (batch, height, width) = sum_f tanh(x[b,f,h,w]) + bias
    base = x_ptr + batch * in_features * height * width
    hw = height * width
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for feat in range(in_features):
            vals = tl.load(base + feat * hw + offs, mask=mask, other=0.0)
            acc += tl.math.tanh(vals)
        bias = tl.load(bias_ptr)
        result = acc + bias
        out_base = out_ptr + batch * hw + offs
        tl.store(out_base, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (batch,)
        _tanh_sum_kernel[grid](
            x, self.bias, out, in_features, height, width,
            BLOCK=BLOCK,
        )
        return out

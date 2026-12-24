import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, height, width,
                      BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    # x is [batch, in_features, height, width]; sum over dim=1 (in_features)
    base = x_ptr + batch * in_features * height * width
    hw = height * width
    total = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for feat in range(in_features):
        # process this feature plane [height*width] in tiles
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(base + feat * hw + offs, mask=mask, other=0.0)
            total += tl.sum(tl.math.tanh(vals))
    bias = tl.load(bias_ptr)
    result = total + bias
    tl.store(out_ptr + batch, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (batch,)
        _tanh_sum_kernel[grid](
            x, self.bias, out, in_features, height, width,
            BLOCK=BLOCK,
        )
        return out

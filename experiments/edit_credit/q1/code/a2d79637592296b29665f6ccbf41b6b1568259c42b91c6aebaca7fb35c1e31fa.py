import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, height, width,
                      BLOCK: tl.constexpr):
    # Each program handles one (batch, height, width) output element.
    # Sum tanh over the in_features axis (dim=1).
    hw = height * width
    idx = tl.program_id(0)
    b = idx // hw
    hw_idx = idx % hw
    h = hw_idx // width
    w = hw_idx % width
    # x layout: (batch, in_features, height, width)
    base = x_ptr + b * in_features * height * width + h * width + w
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for f in range(0, in_features, BLOCK):
        offs = f + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(base + offs * height * width, mask=mask, other=0.0)
        total += tl.sum(tl.math.tanh(vals), axis=0)
    bias = tl.load(bias_ptr)
    out_idx = b * hw + h * width + w
    tl.store(out_ptr + out_idx, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.height = 32
        self.width = 32

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, 1, self.height, self.width),
                          device=x.device, dtype=x.dtype)
        grid = (batch * self.height * self.width,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            self.in_features, self.height, self.width,
            BLOCK=32,
        )
        return out

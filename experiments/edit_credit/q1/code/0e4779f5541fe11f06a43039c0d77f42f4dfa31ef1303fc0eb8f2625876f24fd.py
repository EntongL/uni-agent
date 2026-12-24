import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, out_ptr, bias_ptr,
    in_features, height, width,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    x_base = x_ptr + batch * in_features * height * width
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for i in range(0, in_features * height * width, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        vals = tl.load(x_base + offs)
        vals = tl.math.tanh(vals)
        total += tl.sum(vals)
    b = tl.load(bias_ptr)
    out_ptr + batch * 1
    tl.store(out_ptr + batch, total + b)


def _run(x, bias):
    batch = x.shape[0]
    in_features = x.shape[1]
    height = x.shape[2]
    width = x.shape[3]
    out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
    BLOCK = 4096
    grid = (batch,)
    _tanh_sum_bias_kernel[grid](
        x, out, bias, in_features, height, width,
        BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _run(x, self.bias)

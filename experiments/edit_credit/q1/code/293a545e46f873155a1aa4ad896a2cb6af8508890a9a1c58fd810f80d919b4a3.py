import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, height, width):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    base = x_ptr + b * in_features * height * width
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for i in range(0, in_features):
        acc += tl.math.tanh(tl.load(base + (i * height + h) * width + w))
    bias_val = tl.load(bias_ptr)
    tl.store(out_ptr + (b * height + h) * width + w, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        b, f, h, w = x.shape
        out = torch.empty((b, 1, h, w), device=x.device, dtype=x.dtype)
        _tanh_sum_kernel[(b, h, w)](
            x, self.bias, out, f, h, w
        )
        return out

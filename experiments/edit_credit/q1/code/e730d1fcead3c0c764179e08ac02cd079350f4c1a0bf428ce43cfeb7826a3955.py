import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                      in_features, height, width,
                      BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    x_base = x_ptr + batch * in_features * height * width
    total = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, in_features * height * width, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < in_features * height * width
        vals = tl.load(x_base + offs, mask=mask, other=0.0)
        total += tl.sum(tl.math.tanh(vals))
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + batch, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        numel = self.in_features * x.shape[2] * x.shape[3]
        BLOCK = 1024
        _tanh_sum_kernel[(batch,)](
            x, self.bias, out,
            self.in_features, x.shape[2], x.shape[3],
            BLOCK=BLOCK,
        )
        return out

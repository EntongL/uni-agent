import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(x_ptr, bias_ptr, out_ptr,
                          in_features, height, width,
                          BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    base = x_ptr + b * in_features * height * width
    col_off = h * width + w

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(in_features):
        ptr = base + i * height * width + col_off
        x = tl.load(ptr)
        e = tl.exp(-2.0 * x)
        acc += (1.0 - e) / (1.0 + e)

    bias = tl.load(bias_ptr)
    out = acc + bias

    optr = out_ptr + b * height * width + col_off
    tl.store(optr, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        BLOCK = max(1, min(128, width))
        grid = (batch, height, width)
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out,
            in_features, height, width,
            BLOCK=BLOCK,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_all_kernel(x_ptr, bias_ptr, out_ptr,
                         B, D,
                         BLOCK: tl.constexpr):
    b = tl.program_id(0)

    bias_val = tl.load(bias_ptr)

    base = x_ptr + b * D
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, D, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.math.tanh(x)

    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + b, total + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, D = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (B,)
        _tanh_sum_all_kernel[grid](x, self.bias, out, B, D, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, IN_F, HW, BLOCK: tl.constexpr):
    # Each program handles one batch element (b).
    b = tl.program_id(0)
    base = X + b * IN_F * HW
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for i in tl.range(0, IN_F * HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < IN_F * HW
        v = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.sum(tl.math.tanh(v))
    bias = tl.load(Bias)
    tl.store(Out + b, acc + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _tanh_sum_kernel[grid](x, self.bias, out, self.in_features, x.shape[2] * x.shape[3], BLOCK=4096)
        return out

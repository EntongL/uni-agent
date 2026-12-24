import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    X, BIAS, OUT,
    in_features, height, width,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    base = pid * in_features * height * width
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for f in range(in_features):
        offset = base + f * height * width + h * width + w
        x = tl.load(X + offset)
        acc += tl.math.tanh(x)

    b = tl.load(BIAS)
    tl.store(OUT + pid * height * width + h * width + w, acc + b)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_features, height, width = x.shape
        out = torch.empty((batch_size, 1, height, width), dtype=x.dtype, device=x.device)
        grid = (batch_size, height, width)
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out,
            in_features, height, width,
            BLOCK_SIZE=1,
        )
        return out

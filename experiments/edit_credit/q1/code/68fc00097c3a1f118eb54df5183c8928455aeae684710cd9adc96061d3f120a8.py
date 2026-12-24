import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(X, BIAS, OUT, in_features, height, width):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    base = b * in_features * height * width
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for f in range(in_features):
        offset = base + f * height * width + h * width + w
        acc += tl.math.tanh(tl.load(X + offset))

    bias_val = tl.load(BIAS)
    out_offset = b * height * width + h * width + w
    tl.store(OUT + out_offset, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (B, H, W)
        _tanh_sum_bias_kernel[grid](x, self.bias, out, F, H, W)
        return out


if __name__ == "__main__":
    in_features = 32
    bias_shape = (1, 1)
    batch_size = 16
    height, width = 32, 32
    m = ModelNew(in_features, bias_shape)
    x = torch.randn(batch_size, in_features, height, width)
    o = m(x)
    print(o.shape, o.stride(), o.numel())

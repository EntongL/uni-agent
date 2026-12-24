import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, in_features, height, width,
                      BLOCK: tl.constexpr):
    # Each program handles one (batch, h, w) output element
    pid = tl.program_id(0)
    w = pid % width
    h = (pid // width) % height
    batch = pid // (width * height)

    # Sum over in_features (dim=1): X[batch, f, h, w] for f in [0, in_features)
    base = X + (batch * in_features + 0) * height * width + h * width + w
    stride = height * width
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for i in range(0, in_features, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(base + offs * stride, mask=mask, other=0.0)
        total += tl.math.tanh(vals)
    s = tl.sum(total)
    bval = tl.load(Bias)
    out_idx = (batch * height + h) * width + w
    tl.store(Out + out_idx, s + bval)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, 1, self.height, self.width),
                          dtype=x.dtype, device=x.device)
        grid = (batch * self.height * self.width,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            self.in_features, self.height, self.width,
            BLOCK=32,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, IF, H, W, BLOCK: tl.constexpr):
    # X: [batch, IF, H, W]; compute out[b] = sum over (i,h,w) of tanh(x) + bias
    b = tl.program_id(0)
    base = b * IF * H * W
    total = tl.zeros((1,), dtype=X.dtype.element_ty)
    # loop over in_features
    for i in range(IF):
        row_base = base + i * H * W
        # loop over H*W in blocks
        n = H * W
        for off in range(0, n, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < n
            vals = tl.load(X + row_base + idx, mask=mask)
            t = tl.math.tanh(vals)
            total += tl.sum(t)
    bias_val = tl.load(Bias)
    result = total + bias_val
    tl.store(Out + b, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (batch,)
        _tanh_sum_kernel[grid](x, self.bias, out, self.in_features, x.shape[2], x.shape[3], BLOCK=BLOCK)
        return out

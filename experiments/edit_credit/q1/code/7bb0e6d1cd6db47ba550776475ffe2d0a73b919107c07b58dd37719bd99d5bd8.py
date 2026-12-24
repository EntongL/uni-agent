import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_sigmoid_bias_kernel(x_ptr, bias_ptr, out_ptr,
                              num_features, height, width,
                              BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * num_features * height * width
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for f in range(num_features):
        offs = tl.arange(0, BLOCK)
        mask = offs < (height * width)
        vals = tl.load(base + f * height * width + offs, mask=mask, other=0.0)
        total += vals
    mean = tl.sum(total) / (num_features * height * width)
    sig = tl.sigmoid(mean)
    b = tl.load(bias_ptr)
    out_ptr[batch] = sig + b


class ModelNew(nn.Module):
    def __init__(self, num_features, bias_shape):
        super().__init__()
        self.num_features = num_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch,), dtype=x.dtype, device=x.device)
        block = 1024
        grid = (batch,)
        _mean_sigmoid_bias_kernel[grid](
            x, self.bias, out,
            self.num_features, height, width,
            BLOCK=block,
        )
        return out

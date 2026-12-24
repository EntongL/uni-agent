import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, out_ptr, bias_ptr,
    in_features, height, width,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    batch = tl.program_id(0)
    feat = tl.program_id(1)

    base = x_ptr + ((batch * in_features + feat) * height * width)
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for h0 in range(0, height, BLOCK_H):
        for w0 in range(0, width, BLOCK_W):
            rows = h0 + tl.arange(0, BLOCK_H)
            cols = w0 + tl.arange(0, BLOCK_W)
            mask = (rows < height) & (cols < width)
            vals = tl.load(base + rows * width + cols, mask=mask, other=0.0)
            acc += tl.math.tanh(vals.to(tl.float32))
    total = tl.sum(acc)
    bias_val = tl.load(bias_ptr)
    out_ptr[batch] = total + bias_val


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), device=x.device, dtype=torch.float32)
        grid = (batch_size, self.in_features)
        _tanh_sum_bias_kernel[grid](
            x, out, self.bias,
            self.in_features, self.height, self.width,
            BLOCK_H=32, BLOCK_W=32,
        )
        return out

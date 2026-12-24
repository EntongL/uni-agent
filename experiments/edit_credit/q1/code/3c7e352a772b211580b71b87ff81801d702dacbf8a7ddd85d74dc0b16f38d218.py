import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    height, width, in_features,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    batch = tl.program_id(0)
    h_start = tl.program_id(1) * BLOCK_H
    w_start = tl.program_id(2) * BLOCK_W

    # output element index in the batch's (height*width) reduction output
    out_idx = (h_start + tl.arange(0, BLOCK_H)) * width + (w_start + tl.arange(0, BLOCK_W))

    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for f in range(in_features):
        # x is (batch, in_features, height, width)
        base = ((batch * in_features + f) * height + h_start + tl.arange(0, BLOCK_H)) * width \
            + (w_start + tl.arange(0, BLOCK_W))
        vals = tl.load(x_ptr + base)
        total += tl.exp(2 * vals) / (tl.exp(2 * vals) + 1)

    bias = tl.load(bias_ptr)
    result = total + bias
    tl.store(out_ptr + batch * height * width + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch, (height + BLOCK_H - 1) // BLOCK_H, (width + BLOCK_W - 1) // BLOCK_W)
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out, height, width, self.in_features,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out

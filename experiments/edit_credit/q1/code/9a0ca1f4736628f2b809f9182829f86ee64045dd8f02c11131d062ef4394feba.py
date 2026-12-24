import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_linear_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    out_tile = out_features // BLOCK_OUT
    out_start = (pid % out_tile) * BLOCK_OUT
    batch_start = (pid // out_tile) * BLOCK_IN

    # load masked x tile: [BLOCK_IN, in_features]
    in_offs = tl.arange(0, in_features)
    row_offs = batch_start + tl.arange(0, BLOCK_IN)
    x = tl.load(x_ptr + row_offs[:, None] * in_features + in_offs[None, :])
    mask = ((x > 0) | (x < 1)).to(tl.float32)

    # load weight tile: [out_features, in_features] -> we need [BLOCK_OUT, in_features]
    out_offs = out_start + tl.arange(0, BLOCK_OUT)
    w = tl.load(weight_ptr + out_offs[:, None] * in_features + in_offs[None, :])

    # y = mask @ w^T  -> [BLOCK_IN, BLOCK_OUT]
    y = tl.dot(mask, tl.trans(w))

    # add bias
    bias = tl.load(bias_ptr + out_offs)
    y = y + bias[None, :]

    tl.store(out_ptr + row_offs[:, None] * out_features + out_offs[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.float()
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        BLOCK_IN = 16
        BLOCK_OUT = 64
        grid = (batch_size // BLOCK_IN * (out_features // BLOCK_OUT),)
        _mask_linear_bias_kernel[grid](
            x, self.linear.weight, self.bias, out,
            batch_size, in_features, out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # Each program handles one row (batch element)
    row = tl.program_id(0)
    x_row = x_ptr + row * in_features

    # Accumulate sum of selu(linear(x)) over out_features
    total = tl.zeros((1,), dtype=tl.float32)
    for out_start in range(0, out_features, BLOCK_OUT):
        out_idx = out_start + tl.arange(0, BLOCK_OUT)
        out_mask = out_idx < out_features
        # w is [out_features, in_features], b is [out_features]
        # Compute dot product for each out in this block
        w_block = tl.load(w_ptr + out_idx[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :],
                          mask=out_mask[:, None] & (tl.arange(0, BLOCK_IN)[None, :] < in_features),
                          other=0.0)
        x_block = tl.load(x_row + tl.arange(0, BLOCK_IN),
                          mask=tl.arange(0, BLOCK_IN) < in_features, other=0.0)
        # y = w @ x + b  for each out
        y = tl.sum(w_block * x_block[None, :], axis=1)
        b_val = tl.load(b_ptr + out_idx, mask=out_mask, other=0.0)
        y = y + b_val
        # selu
        alpha: tl.constexpr = 1.6732632423543772
        scale: tl.constexpr = 1.0507009873554805
        selu_y = tl.where(y > 0, y, alpha * tl.exp(y) - alpha)
        selu_y = scale * selu_y
        total += tl.sum(tl.where(out_mask, selu_y, 0.0), axis=0)

    result = total / out_features
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BLOCK_IN = 512
        BLOCK_OUT = 64
        grid = (x.shape[0],)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out

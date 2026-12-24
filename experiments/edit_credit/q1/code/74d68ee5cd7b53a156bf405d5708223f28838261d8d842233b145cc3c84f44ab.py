import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             in_features, out_features,
                             BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * in_features

    total = tl.zeros((1,), dtype=tl.float32)
    for o in range(0, out_features, BLOCK_OUT):
        acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
        for i in range(0, in_features, BLOCK_IN):
            x_tile = tl.load(x_row + i + tl.arange(0, BLOCK_IN))
            w_tile = tl.load(w_ptr + (o + tl.arange(0, BLOCK_OUT))[:, None] * in_features
                             + (i + tl.arange(0, BLOCK_IN))[None, :])
            acc += tl.sum(w_tile * x_tile[None, :], axis=1)

        bias = tl.load(b_ptr + o + tl.arange(0, BLOCK_OUT))
        y = acc + bias

        selu_alpha = 1.6732632423543772
        selu_lambda = 1.0507009873554805
        result = tl.where(y > 0, selu_lambda * y, selu_lambda * selu_alpha * (tl.exp(y) - 1))

        total += tl.sum(result)

    mean_val = total / out_features
    tl.store(out_ptr + row, mean_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        BLOCK_IN = 32
        BLOCK_OUT = 32
        grid = (x.shape[0],)
        _selu_linear_mean_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out

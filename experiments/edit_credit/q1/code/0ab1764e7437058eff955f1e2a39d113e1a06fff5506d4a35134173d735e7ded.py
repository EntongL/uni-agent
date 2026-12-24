import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_linear_glu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_features,
    BLOCK_IN: tl.constexpr,
):
    row = tl.program_id(0)

    # Load x row and negate
    x_vals = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
    x_vals = -x_vals

    # Load first half of weight: rows 0..in-1, shape [in, in]
    w_first = tl.load(weight_ptr + tl.arange(0, BLOCK_IN)[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    result_first = tl.sum(x_vals[None, :] * w_first, axis=1)

    # Load second half of weight: rows in..2*in-1, shape [in, in]
    w_second = tl.load(weight_ptr + (in_features + tl.arange(0, BLOCK_IN))[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    result_second = tl.sum(x_vals[None, :] * w_second, axis=1)

    # Load biases
    b_first = tl.load(bias_ptr + tl.arange(0, BLOCK_IN))
    b_second = tl.load(bias_ptr + in_features + tl.arange(0, BLOCK_IN))

    result_first += b_first
    result_second += b_second

    # GLU: first * sigmoid(second)
    out = result_first * tl.sigmoid(result_second)

    tl.store(out_ptr + row * in_features + tl.arange(0, BLOCK_IN), out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear_layer = nn.Linear(in_features, 2 * in_features)
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], self.in_features, device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _neg_linear_glu_kernel[grid](
            x, self.linear_layer.weight, self.linear_layer.bias, out,
            self.in_features,
            BLOCK_IN=self.in_features,
        )
        return out

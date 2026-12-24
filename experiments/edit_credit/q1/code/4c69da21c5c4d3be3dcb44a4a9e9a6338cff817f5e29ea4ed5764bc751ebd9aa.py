import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
    result = tl.zeros((BLOCK_OUT,), dtype=x_row.dtype)
    for off in range(0, out_features, BLOCK_OUT):
        cols = off + tl.arange(0, BLOCK_OUT)
        mask = cols < out_features
        w_tile = tl.load(w_ptr + cols[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :], mask=mask[:, None], other=0.0)
        result += tl.sum(w_tile * x_row[None, :], axis=1)
    b = tl.load(b_ptr + tl.arange(0, BLOCK_OUT), mask=tl.arange(0, BLOCK_OUT) < out_features, other=0.0)
    result = result + b
    result = result * tl.sigmoid(result)
    val = tl.max(result)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        BLOCK_IN = triton.next_power_of_2(self.in_features)
        BLOCK_OUT = triton.next_power_of_2(self.out_features)
        grid = (x.shape[0],)
        _linear_silu_max_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out

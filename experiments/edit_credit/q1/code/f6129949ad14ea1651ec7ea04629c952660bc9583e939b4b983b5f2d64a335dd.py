import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    in_off = tl.arange(0, BLOCK_IN)
    out_off = tl.arange(0, BLOCK_OUT)
    x_mask = in_off < in_features
    y_mask = out_off < out_features
    x = tl.load(x_ptr + row * in_features + in_off, mask=x_mask, other=0.0)
    w = tl.load(w_ptr + out_off[:, None] * in_features + in_off[None, :], mask=x_mask[None, :], other=0.0)
    y = tl.sum(x[None, :] * w, axis=1)
    bias = tl.load(b_ptr + out_off, mask=y_mask, other=0.0)
    y = y + bias
    y = y * tl.sigmoid(y)
    m = tl.max(y, axis=0)
    tl.store(out_ptr + row, m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        _linear_silu_max_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, out,
            self.linear.in_features, self.linear.out_features,
            BLOCK_IN=self.linear.in_features, BLOCK_OUT=self.linear.out_features,
        )
        return out

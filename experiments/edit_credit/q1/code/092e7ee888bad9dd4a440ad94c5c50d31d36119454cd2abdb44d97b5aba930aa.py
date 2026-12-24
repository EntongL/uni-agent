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

    result = tl.full((BLOCK_OUT,), float('-inf'), dtype=x_row.dtype)
    for off in range(0, out_features, BLOCK_OUT):
        cols = off + tl.arange(0, BLOCK_OUT)
        mask = cols < out_features
        w = tl.load(w_ptr + cols * in_features + tl.arange(0, BLOCK_IN),
                    mask=mask[:, None], other=0.0)
        acc = tl.sum(w * x_row[None, :], axis=1)
        bias = tl.load(b_ptr + cols, mask=mask, other=0.0)
        val = acc + bias
        val = val * tl.sigmoid(val)
        result = tl.maximum(result, tl.where(mask, val, float('-inf')))

    tl.store(out_ptr + row, tl.max(result))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _linear_silu_max_kernel[grid](
            x, weight, bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=_next_pow2(self.in_features),
            BLOCK_OUT=_next_pow2(self.out_features),
        )
        return out

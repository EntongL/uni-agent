import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    BLK_I: tl.constexpr,
    BLK_O: tl.constexpr,
):
    row = tl.program_id(0)
    out_col = tl.program_id(1)
    # Compute a tile of the output: [BLK_O] elements for this row
    acc = tl.zeros([BLK_O], dtype=tl.float32)
    for i in range(0, in_features, BLK_I):
        x_vals = tl.load(x_ptr + row * in_features + i + tl.arange(0, BLK_I))
        # W is [out_features, in_features]
        # We want W[out_col:out_col+BLK_O, i:i+BLK_I]
        w_vals = tl.load(w_ptr + (out_col + tl.arange(0, BLK_O))[:, None] * in_features + (i + tl.arange(0, BLK_I))[None, :])
        acc += tl.sum(x_vals[None, :] * w_vals, axis=1)
    bias = tl.load(b_ptr + out_col + tl.arange(0, BLK_O))
    result = acc + bias
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)
    tl.store(out_ptr + row * out_features + out_col + tl.arange(0, BLK_O), result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, self.out_features), dtype=x.dtype, device=x.device)
        grid = (batch, self.out_features // 64)
        _linear_sigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            in_features=self.in_features,
            out_features=self.out_features,
            BLK_I=128,
            BLK_O=64,
            num_warps=4,
        )
        return out

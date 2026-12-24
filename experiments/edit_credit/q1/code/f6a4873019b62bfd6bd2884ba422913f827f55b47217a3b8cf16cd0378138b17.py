import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    BLK_O: tl.constexpr,
):
    row = tl.program_id(0)
    # Each program computes BLK_O outputs for this row
    o_start = tl.program_id(1) * BLK_O
    # Load x row into registers: [in_features]
    # in_features = 1024, so we load it all at once
    x_full = tl.load(x_ptr + row * in_features + tl.arange(0, in_features))
    # For each output neuron in our block, compute dot product
    for o in range(o_start, o_start + BLK_O):
        # W[o, :] is at w_ptr + o * in_features
        w_row = tl.load(w_ptr + o * in_features + tl.arange(0, in_features))
        val = tl.sum(x_full * w_row)
        bias = tl.load(b_ptr + o)
        result = val + bias
        result = tl.sigmoid(result)
        result = tl.sigmoid(result)
        tl.store(out_ptr + row * out_features + o, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, self.out_features), dtype=x.dtype, device=x.device)
        grid = (batch, self.out_features // 32)
        _linear_sigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            in_features=self.in_features,
            out_features=self.out_features,
            BLK_O=32,
            num_warps=4,
        )
        return out

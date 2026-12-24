import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    BATCH: tl.constexpr,
    BLK_I: tl.constexpr,
    BLK_O: tl.constexpr,
):
    # each program handles one row, loops over in_features in tiles
    row = tl.program_id(0)
    if row >= BATCH:
        return
    # load input row in tiles
    acc = tl.zeros([BLK_O], dtype=tl.float32)
    for i in range(0, in_features, BLK_I):
        x_vals = tl.load(x_ptr + row * in_features + i + tl.arange(0, BLK_I))
        # load weight tile [BLK_I, BLK_O]
        w_vals = tl.load(w_ptr + (i + tl.arange(0, BLK_I))[:, None] * out_features + tl.arange(0, BLK_O)[None, :])
        acc += tl.sum(x_vals[:, None] * w_vals, axis=0)
    # add bias
    bias = tl.load(b_ptr + tl.arange(0, BLK_O))
    result = acc + bias
    # double sigmoid
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)
    tl.store(out_ptr + row * out_features + tl.arange(0, BLK_O), result.to(out_ptr.dtype.element_type))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, self.out_features), dtype=x.dtype, device=x.device)
        in_features = self.in_features
        out_features = self.out_features
        grid = (batch,)
        _linear_sigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            in_features=in_features,
            out_features=out_features,
            BATCH=batch,
            BLK_I=128,
            BLK_O=64,
            num_warps=4,
        )
        return out

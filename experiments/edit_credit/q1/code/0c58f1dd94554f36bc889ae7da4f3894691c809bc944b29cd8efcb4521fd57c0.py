import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    x_ptr, W_ptr, b_ptr, out_ptr,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
):
    row = tl.program_id(0)
    i_off = tl.arange(0, in_features)
    j_off = tl.arange(0, out_features)

    # x row: (in,)
    x_row = tl.load(x_ptr + row * in_features + i_off)

    # W block: (out, in); W is (out_features, in_features)
    W_block = tl.load(W_ptr + j_off[:, None] * in_features + i_off[None, :])
    b_block = tl.load(b_ptr + j_off)  # (out,)

    prods = W_block * x_row[None, :]  # (out, in)
    y = tl.sum(prods, axis=1) + b_block  # (out,)

    # log_softmax over out_features (axis 0 of y)
    mx = tl.max(y, axis=0)
    e = tl.exp(y - mx)
    s = tl.sum(e, axis=0)
    lse = mx + tl.log(s)
    ls = y - lse  # (out,)

    isnan_res = (ls != ls)  # NaN detector

    tl.store(out_ptr + row * out_features + j_off, isnan_res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        in_features = self.linear.in_features
        out_features = self.linear.out_features
        x2d = x.reshape(-1, in_features)
        M = x2d.shape[0]
        out = torch.empty((M, out_features), device=x.device, dtype=torch.bool)
        W = self.linear.weight
        b = self.linear.bias
        _lin_logsoftmax_isnan_kernel[(M,)](
            x2d, W, b, out, in_features, out_features
        )
        return out

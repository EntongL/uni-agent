import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_softplus_sum_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch: tl.constexpr, in_features: tl.constexpr, hidden_features: tl.constexpr,
    BLOCK_IN: tl.constexpr, BLOCK_HIDDEN: tl.constexpr,
):
    # load x: [batch, BLOCK_IN]
    x_vals = tl.load(x_ptr + tl.arange(0, batch)[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    # load W: [BLOCK_HIDDEN, BLOCK_IN]
    w_vals = tl.load(weight_ptr + tl.arange(0, BLOCK_HIDDEN)[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    # y = x @ W^T: [batch, BLOCK_HIDDEN]
    # x is [batch, BLOCK_IN], W is [BLOCK_HIDDEN, BLOCK_IN]
    # y[i,j] = sum_k x[i,k] * W[j,k]
    y = tl.sum(x_vals[:, :, None] * w_vals[None, :, :], axis=2)
    # add bias
    b_vals = tl.load(bias_ptr + tl.arange(0, BLOCK_HIDDEN))
    y = y + b_vals[None, :]
    # mish: y * tanh(softplus(y))
    sp = tl.log(1.0 + tl.exp(y))
    e2 = tl.exp(2.0 * sp)
    tanh_sp = (e2 - 1.0) / (e2 + 1.0)
    mish = y * tanh_sp
    # softplus(mish)
    result = tl.log(1.0 + tl.exp(mish))
    total = tl.sum(result)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, hidden_features)

    def forward(self, x):
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        batch = x.shape[0]
        BLOCK_IN = triton.next_power_of_2(self.in_features)
        BLOCK_HIDDEN = triton.next_power_of_2(self.hidden_features)
        _linear_mish_softplus_sum_kernel[(1,)](
            x, self.linear.weight, self.linear.bias, out,
            batch=batch,
            in_features=self.in_features,
            hidden_features=self.hidden_features,
            BLOCK_IN=BLOCK_IN,
            BLOCK_HIDDEN=BLOCK_HIDDEN,
        )
        return out

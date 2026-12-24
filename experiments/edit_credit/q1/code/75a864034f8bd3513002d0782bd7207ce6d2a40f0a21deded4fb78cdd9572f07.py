import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_softplus_sum_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_features: tl.constexpr, hidden_features: tl.constexpr,
    BLOCK_IN: tl.constexpr, BLOCK_HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    x_vals = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
    w_vals = tl.load(weight_ptr + tl.arange(0, BLOCK_HIDDEN)[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    y = tl.sum(x_vals[None, :] * w_vals, axis=1)
    b_vals = tl.load(bias_ptr + tl.arange(0, BLOCK_HIDDEN))
    y = y + b_vals
    # mish: x * tanh(softplus(x))
    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(y))
    # tanh(sp) = (exp(2*sp) - 1) / (exp(2*sp) + 1)
    e2 = tl.exp(2.0 * sp)
    tanh_sp = (e2 - 1.0) / (e2 + 1.0)
    mish = y * tanh_sp
    # softplus(mish) = log(1 + exp(mish))
    result = tl.log(1.0 + tl.exp(mish))
    total = tl.sum(result)
    tl.atomic_add(out_ptr, total)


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
        _linear_mish_softplus_sum_kernel[batch](
            x, self.linear.weight, self.linear.bias, out,
            in_features=self.in_features,
            hidden_features=self.hidden_features,
            BLOCK_IN=BLOCK_IN,
            BLOCK_HIDDEN=BLOCK_HIDDEN,
        )
        return out

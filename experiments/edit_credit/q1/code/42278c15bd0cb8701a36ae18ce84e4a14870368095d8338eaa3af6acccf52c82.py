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
    # x: [batch, in_features], weight: [hidden, in], bias: [hidden]
    # out: scalar sum of softplus(mish(x @ W^T + b))
    batch = tl.num_programs(0)
    # each program handles one row of x
    row = tl.program_id(0)
    # load x row
    x_vals = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
    # compute y = x @ W^T + b
    # W is [hidden, in], so W^T is [in, hidden]
    # we need to load W and compute dot
    # load W as [BLOCK_HIDDEN, BLOCK_IN]
    w_vals = tl.load(weight_ptr + tl.arange(0, BLOCK_HIDDEN)[:, None] * in_features + tl.arange(0, BLOCK_IN)[None, :])
    # y = x @ W^T -> [BLOCK_HIDDEN]
    y = tl.sum(x_vals[None, :] * w_vals, axis=1)
    # add bias
    b_vals = tl.load(bias_ptr + tl.arange(0, BLOCK_HIDDEN))
    y = y + b_vals
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    # softplus: ln(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(y))
    mish = y * tl.tanh(sp)
    # softplus of mish
    result = tl.log(1.0 + tl.exp(mish))
    # sum over hidden
    total = tl.sum(result)
    # atomic add to output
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

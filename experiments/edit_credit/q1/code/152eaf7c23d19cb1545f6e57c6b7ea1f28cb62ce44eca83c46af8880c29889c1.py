import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_softplus_sum_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(x_ptr + offs_n, mask=n_mask, other=0.0)
    sp = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(sp)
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
        lin = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        grid = (1,)
        _mish_softplus_sum_kernel[grid](
            lin, out,
            self.hidden_features,
            BLOCK_N=32,
            num_warps=4,
        )
        return out

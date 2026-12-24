import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_hardshrink_kernel(x_ptr, w_ptr, out_ptr, batch, in_features,
                            out_features, BLOCK_IN: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= batch:
        return
    # x is [batch, in_features], w is [out_features, in_features]
    # diag index for batch row pid is pid (batch=32 <= out_features=128)
    x_row = tl.load(x_ptr + pid * in_features + tl.arange(0, BLOCK_IN))
    w_row = tl.load(w_ptr + pid * in_features + tl.arange(0, BLOCK_IN))
    y = tl.sum(x_row * w_row)
    result = tl.where(tl.abs(y) > 0.5, y, 0.0)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        block_in = triton.next_power_of_2(self.in_features)
        _diag_hardshrink_kernel[(x.shape[0],)](
            x, self.linear.weight, out,
            x.shape[0], self.in_features, self.out_features,
            BLOCK_IN=block_in,
        )
        return out

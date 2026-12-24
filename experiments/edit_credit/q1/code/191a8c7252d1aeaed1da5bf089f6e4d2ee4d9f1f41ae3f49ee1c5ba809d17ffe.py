import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(
    x_ptr, out_ptr,
    batch_size, num_features,
    BLOCK_N: tl.constexpr,
):
    # One program per row (batch). dim=1 softmax over num_features.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < num_features
    x = tl.load(x_ptr + row * num_features + offs, mask=mask, other=float('-inf'))
    a = tl.math.acos(x)
    # log_softmax: a - log(sum(exp(a)))
    m = tl.max(a, axis=0)
    e = tl.exp(a - m)
    lse = tl.log(tl.sum(e, axis=0))
    out = a - m - lse
    tl.store(out_ptr + row * num_features + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_features = x.shape
        BLOCK_N = triton.next_power_of_2(num_features)
        _acos_log_softmax_kernel[(batch_size,)](
            x, out,
            batch_size, num_features,
            BLOCK_N=BLOCK_N,
        )
        return out

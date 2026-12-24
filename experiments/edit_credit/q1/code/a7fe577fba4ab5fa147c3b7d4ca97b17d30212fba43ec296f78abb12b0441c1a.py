import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out,
                     n_cols,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = X + pid * n_cols

    acc = tl.zeros((), dtype=tl.int1)
    for start in range(0, n_cols, BLOCK_SIZE):
        col = start + offs
        m = col < n_cols
        v = tl.load(base + col, mask=m, other=0.0)
        acc = tl.logical_or(acc, v != 0.0)

    bval = tl.load(Bias)
    y = tl.where(acc, 1.0, 0.0) + bval
    # GELU (erf-based, approximate='none')
    gelu = y * 0.5 * (1.0 + tl.erf(y * 0.7071067811865476))
    tl.store(Out + pid, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch_size = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((batch_size, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_cols))
        _any_gelu_kernel[(batch_size,)](
            x, self.bias, out,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

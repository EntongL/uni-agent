import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per row. X is (M, N), normalized along the last dim.
    row = tl.program_id(0)
    base = X_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # x = square(input)
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x * x

    mean = tl.sum(x, axis=0) / N
    x = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = x * rstd
    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0)
    y = y * w + b

    tl.store(Out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        M = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _square_layernorm_kernel[(M,)](
            x, self.weight, self.bias, out,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

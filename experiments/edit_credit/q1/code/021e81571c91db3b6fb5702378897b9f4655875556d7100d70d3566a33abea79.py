import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X, W, B, Y,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    # First pass: form s = x^2 and accumulate sum(s) and sum(s^2).
    acc_s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s = x * x
        acc_s += s
        acc_s2 += s * s

    sum_s = tl.sum(acc_s)
    sum_s2 = tl.sum(acc_s2)
    mean = sum_s / N
    var = sum_s2 / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize s = x^2 and apply affine params.
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s = x * x
        w = tl.load(W + idx, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B + idx, mask=mask, other=0.0).to(tl.float32)
        y = (s - mean) * rstd * w + b
        tl.store(ybase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _square_layernorm_kernel[(M,)](
            x, self.weight, self.bias, y,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

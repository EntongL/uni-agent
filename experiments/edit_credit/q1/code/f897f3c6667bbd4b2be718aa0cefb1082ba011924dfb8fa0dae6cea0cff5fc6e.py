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

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += v * v

    mean = tl.sum(acc) / N
    var = tl.sum(acc * acc) / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + idx, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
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
        # Output is written to a fresh buffer, never into x's storage (the
        # reference's x.square() is a view that aliases x).
        y = torch.empty_like(x)
        BLOCK_SIZE = min(1024, triton.next_power_of_2(N))
        _square_layernorm_kernel[(M,)](
            x, self.weight, self.bias, y,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

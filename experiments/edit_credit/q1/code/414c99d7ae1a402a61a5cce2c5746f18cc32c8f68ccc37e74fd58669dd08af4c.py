import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X,  # (M, N) input
    Y,  # (M, N) output
    W,  # (N,) weight
    B,  # (N,) bias
    eps,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = X + row * N

    # Pass 1: mean of squares, scalar accumulation (no multi-element reduction).
    mean = 0.0
    for i in range(0, N):
        x = tl.load(base + i)
        mean += x * x
    mean = mean / N

    # Pass 2: variance, scalar accumulation.
    var = 0.0
    for i in range(0, N):
        x = tl.load(base + i)
        d = x * x - mean
        var += d * d
    var = var / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 3: write normalized output using block loads (no reduction).
    for off in tl.range(0, N, BLOCK_N):
        offs = off + tl.arange(0, BLOCK_N)
        x = tl.load(base + offs)
        w = tl.load(W + offs)
        b = tl.load(B + offs)
        y = (x * x - mean) * rstd * w + b
        tl.store(Y + row * N + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.register_buffer(
            "weight", torch.ones(in_features, dtype=torch.float32)
        )
        self.register_buffer(
            "bias", torch.zeros(in_features, dtype=torch.float32)
        )

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = min(128, triton.next_power_of_2(N))
        _square_layernorm_kernel[(M,)](
            x, y, self.weight, self.bias,
            self.layer_norm_eps, N,
            BLOCK_N=BLOCK_N,
        )
        return y
